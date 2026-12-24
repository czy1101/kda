"""S5000 controlled microbenchmarks. No device access in plan mode."""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from kda_evidence.common import digest, write_json, summarize
from kda_evidence.collect_compiler_artifacts import collect
from kda_evidence.analyze_compiler_artifacts import analyze
from idle_guard import before_run


def matrix():
    rows = []
    for dtype in ("float16", "bfloat16"):
        for n in (257, 1024):
            for tile, stages, warps in [(32,1,4),(64,1,4),(64,2,4),(64,3,4),(64,1,2),(64,1,8)]:
                rows.append(dict(op="gemm", n=n, dtype=dtype, tile=tile, stages=stages, warps=warps))
    for n in (65536, 1048576, 16777216):
        for stride in (1,2,4) if n <= 1048576 else (1,):
            rows.append(dict(op="copy", n=n, stride=stride, tile=1024, warps=4))
    for n in (127,1024,4095):
        for warps in (1,4,8):
            rows.append(dict(op="softmax", n=n, rows=256, warps=warps))
    for path in ("pointer", "descriptor"):
        rows.append(dict(op="transfer", n=2048, path=path, warps=4))
    return rows


def execute(configs, out):
    from probe_environment import inspect_stack
    env = inspect_stack()
    write_json(out / "env.json", env)
    if env["status"] != "matched":
        raise RuntimeError(env["reason"])
    import torch
    import triton
    from study_kernels import gemm, copy_kernel, softmax
    if configs[0]["op"] == "transfer":
        def allocate(size, alignment, stream):
            buf = torch.empty(size + alignment, dtype=torch.uint8, device="musa")
            start = (-buf.data_ptr()) % alignment
            return buf[start:start+size]
        triton.set_allocator(allocate)
    api = torch.musa
    source = digest(Path(__file__).with_name("study_kernels.py"))
    rng = torch.Generator().manual_seed(43)
    runs = []
    for c in configs:
        n, op = c["n"], c["op"]
        tag = op + "-" + "-".join(str(v) for v in list(c.values())[1:])
        row = dict(tag=tag, config=c, samples_us=[], batch=8, warmup=5, status="pending")
        runs.append(row)
        try:
            options = dict(num_warps=c["warps"], num_stages=c.get("stages", 1))
            rng.manual_seed(43)
            if op == "gemm":
                dtype = getattr(torch,c["dtype"])
                # Dyadic nonuniform operands and bounded sums are exact in FP32.
                a,b = [(torch.randint(-8,9,(n,n),generator=rng).float()/16).to(dtype) for _ in range(2)]
                ref = a.float() @ b.float()
                x,y = a.to("musa"), b.to("musa")
                z = torch.empty_like(x,dtype=torch.float32)
                tile = c["tile"]
                grid = (triton.cdiv(n,tile),)*2
                fn,args = gemm[grid],(x,y,z,n,tile)
            elif op == "transfer":
                from study_kernels import transfer
                ref = torch.arange(n*n,dtype=torch.float32).reshape(n,n)
                x,z = ref.to("musa"),torch.empty_like(ref,device="musa")
                grid = (n//32,n//32)
                fn,args = transfer[grid],(x,z,n,c["path"]=="descriptor")
            elif op == "copy":
                stride = c["stride"]
                data = torch.arange(n*stride,dtype=torch.float32)
                ref = data[::stride]
                x,z = data.to("musa"),torch.empty(n,device="musa")
                grid = (triton.cdiv(n,c["tile"]),)
                fn,args = copy_kernel[grid],(x,z,n,stride,c["tile"])
            else:
                data = torch.randn((c["rows"],n),generator=rng)*5
                ref = torch.softmax(data,dim=1)
                x = data.to("musa")
                z = torch.empty_like(x)
                grid = (c["rows"],)
                fn,args = softmax[grid],(x,z,n,triton.next_power_of_2(n))
            z.fill_(float("nan"))
            compiled = fn(*args,**options)
            api.synchronize()
            meta = dict(backend="musa", source_sha256=source, signature=str(x.dtype),
                        shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype),
                        grid=grid, config=c, target=env["target"], versions=env, candidate=tag)
            folder = out/tag
            manifest = collect(compiled,folder,meta)
            analysis = analyze(folder/"manifest.json")
            features = analysis["static_features"]
            row.update(resources=manifest["resources"], ttgir=features.get("ttgir"), llir=features.get("llir"))
            tol = dict(atol=2e-6, rtol=2e-5) if op=="softmax" else dict(atol=0,rtol=0)
            actual = z.cpu()
            row.update(max_error=(actual-ref).abs().max().item(), tolerance=tol)
            torch.testing.assert_close(actual,ref,**tol)
            for _ in range(row["warmup"]):
                fn(*args,**options)
            api.synchronize()
            row["status"] = "correct"
            row["launch"] = (fn,args,options)
        except Exception as exc:
            row.update(status="failed", reason=str(exc)[:1300])
            if "max_error" in row:
                row["max_error"] = str(row["max_error"])
    valid = [r for r in runs if r["status"]=="correct"]
    order = random.Random(43)
    for _ in range(15):
        order.shuffle(valid)
        for row in valid:
            fn,args,options = row["launch"]
            start,end = api.Event(enable_timing=True),api.Event(enable_timing=True)
            start.record()
            for _ in range(row["batch"]):
                fn(*args,**options)
            end.record()
            end.synchronize()
            row["samples_us"].append(start.elapsed_time(end)*1000/row["batch"])
    if valid:
        from torch_trace import capture
        def sweep():
            for case in valid:
                kernel, inputs, opts = case["launch"]
                kernel(*inputs, **opts)
        write_json(out/"trace-order.json",[case["tag"] for case in valid])
        try:
            trace = capture(sweep, out/"trace", repeat=9)
            events = sorted(trace["kernels"], key=lambda e:e["start_us"])
            if configs[0]["op"] == "transfer":
                auxiliary = [e for e in events if "KernelFill<" in e["name"]]
                if auxiliary:
                    if len(auxiliary)!=9 or len(events)!=27:
                        raise ValueError("Unexpected descriptor helper count")
                    slot = next(i for i,r in enumerate(valid) if r["config"]["path"]=="descriptor")
                    if any("KernelFill<" not in e["name"] for e in events[slot::3]):
                        raise ValueError("Unexpected helper order")
                    valid[slot]["helper_us"] = [e["duration_us"] for e in auxiliary]
                    events = [e for e in events if "KernelFill<" not in e["name"]]
            if len(events)!=9*len(valid) or len({e["stream"] for e in events})!=1:
                raise ValueError("Capture count or stream mismatch")
            for idx,case in enumerate(valid):
                matches = events[idx::len(valid)]
                name = {"copy":"copy_kernel"}.get(case["config"]["op"], case["config"]["op"])
                if any(name not in e["name"] for e in matches):
                    raise ValueError("Kernel identity mismatch")
            for idx,case in enumerate(valid):
                durations = [e["duration_us"] for e in events[idx::len(valid)]]
                case["trace_samples_us"] = durations
                case["trace_statistics"] = summarize(durations)
        except Exception as exc:
            write_json(out/"trace-error.json",dict(reason=str(exc)))
    for row in valid:
        del row["launch"]
        row["statistics"] = summarize(row["samples_us"])
        row["status"] = "noisy" if row["statistics"]["cv"] > .05 else "measured"
    write_json(out/"results.json", runs)
    print(out,len(valid),"correct of",len(runs))
    if len(valid)!=len(runs):
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--op",choices=["gemm","softmax","copy","transfer"],required=True)
    p.add_argument("--dtype",choices=["float16","bfloat16"],default="float16")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--execute",action="store_true")
    a = p.parse_args()
    configs = [c for c in matrix() if c["op"]==a.op and c.get("dtype",a.dtype)==a.dtype]
    a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/"plan.json",configs)
    if a.execute:
        reason = before_run()
        if reason:
            write_json(a.output/"blocked.json",dict(reason=reason))
            raise SystemExit(reason)
        execute(configs,a.output)


if __name__ == "__main__":
    main()
