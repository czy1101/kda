"""Compare preallocated two-launch and fused residual softmax on MUSA."""
import argparse
from pathlib import Path
import random
import sys
from idle_guard import before_run
from probe_environment import inspect_stack
from torch_trace import capture
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from kda_evidence.common import digest, write_json, summarize
from kda_evidence.collect_compiler_artifacts import collect


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    if not args.execute:
        p.error("Use --execute for the bounded comparison")
    reason = before_run()
    if reason:
        raise SystemExit(reason)
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    env = inspect_stack()
    write_json(out/"env.json",env)
    if env["status"] != "matched":
        raise RuntimeError(env["reason"])
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def residual_add(X,R,Z,N:tl.constexpr):
        i = tl.program_id(0)*1024+tl.arange(0,1024)
        tl.store(Z+i,tl.load(X+i,i<N,0.)+tl.load(R+i,i<N,0.),i<N)

    @triton.jit
    def normalize(X,R,Y,N:tl.constexpr,T:tl.constexpr,FUSED:tl.constexpr):
        i = tl.arange(0,T)
        off = tl.program_id(0)*N+i
        x = tl.load(X+off,i<N,-float("inf"))
        if FUSED:
            x += tl.load(R+off,i<N,0.)
        e = tl.exp(x-tl.max(x,0))
        tl.store(Y+off,e/tl.sum(e,0),i<N)

    api = torch.musa
    g = torch.Generator().manual_seed(83)
    runs = []
    for rows,n in ((256,127),(256,1024),(256,4095),(2048,4096)):
        data = torch.randn((rows,n),generator=g)*3
        residual = torch.randn((rows,n),generator=g)
        ref = torch.softmax(data+residual,dim=1)
        x,r = data.to("musa"),residual.to("musa")
        z,y = torch.empty_like(x),torch.empty_like(x)
        t = triton.next_power_of_2(n)
        add_grid = (triton.cdiv(rows*n,1024),)

        def launch(fused):
            first = None
            if not fused:
                first = residual_add[add_grid](x,r,z,rows*n,num_warps=4,num_stages=1)
            last = normalize[(rows,)](x if fused else z,r,y,n,t,fused,num_warps=4,num_stages=1)
            return first,last

        results = {}
        for fused in (False,True):
            y.fill_(float("nan"))
            first,last = launch(fused)
            actual = y.cpu()
            torch.testing.assert_close(actual,ref,atol=2e-6,rtol=2e-5)
            for label,kernel,grid in [("add",first,add_grid),("norm",last,(rows,))]:
                if kernel is None:
                    continue
                tag = f"{rows}-{n}-{fused}-{label}"
                collect(kernel,out/tag,dict(backend="musa",source_sha256=digest(__file__),
                        signature="fp32",shape=[rows,n],stride=[n,1],dtype="float32",
                        grid=grid,config=dict(warps=4,stages=1,fused=fused),
                        target=env["target"],versions=env,candidate=tag))
            results[fused] = dict(max_abs_error=float((actual-ref).abs().max()),samples_us=[])
            for _ in range(8):
                launch(fused)
        api.synchronize()
        for i in range(20):
            for fused in ((False,True) if i%2==0 else (True,False)):
                start,end = api.Event(enable_timing=True),api.Event(enable_timing=True)
                start.record()
                for _ in range(8):
                    launch(fused)
                end.record()
                end.synchronize()
                results[fused]["samples_us"].append(start.elapsed_time(end)*1000/8)
        for fused in (False,True):
            d = results[fused]
            d["stats"] = summarize(d["samples_us"])
            trace = capture(lambda:launch(fused),out/f"trace-{rows}-{n}-{fused}",repeat=9)
            events = sorted(trace["kernels"],key=lambda e:e["start_us"])
            expected = ["normalize"] if fused else ["residual_add","normalize"]
            if [e["name"] for e in events]!=expected*9:
                raise RuntimeError("Unexpected kernel sequence")
            d["device_us"] = [sum(e["duration_us"] for e in events[i:i+len(expected)])
                              for i in range(0,len(events),len(expected))]
            d["device_stats"] = summarize(d["device_us"])
        runs.append(dict(shape=[rows,n],split=results[False],fused=results[True]))
        write_json(out/"results.json",runs)
        print(rows,n,[(round(d["stats"]["median_us"],2),round(d["stats"]["cv"],3),
                        round(d["device_stats"]["median_us"],2)) for d in results.values()])


if __name__=="__main__":
    main()
