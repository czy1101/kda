"""Isolated TLE API and exclusive scan correctness probe."""
import argparse
from pathlib import Path
import json
from idle_guard import before_run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--execute",action="store_true")
    a = p.parse_args()
    if not a.execute:
        p.error("Explicit --execute required")
    reason = before_run()
    if reason:
        raise SystemExit(reason)
    import torch
    import torch_musa
    import triton
    import triton.language as tl
    import triton.experimental.tle.language as tle
    import triton.experimental.tle.language.gpu.mthreads as mt
    from probe_environment import check_device, check_target
    result = dict(device=check_device(torch),target=check_target(triton.runtime.driver.active.get_current_target()),
                  markers={k:getattr(mt,k) for k in dir(mt) if k.startswith("MTHREADS_")},passed=[])
    a.output.mkdir(parents=True,exist_ok=False)

    @triton.jit
    def scan(X,Y,T,N:tl.constexpr):
        i = tl.arange(0,N)
        x = tl.load(X+i)
        prefix,total = tle.cumsum(x,axis=0)
        tl.store(Y+i,prefix)
        tl.store(T,total)

    try:
        for n in (32,128,256):
            x = torch.arange(n,dtype=torch.int32)%7-3
            dev = x.to("musa")
            y = torch.empty_like(dev)
            t = torch.empty(1,dtype=torch.int32,device="musa")
            kernel = scan[(1,)](dev,y,t,n,num_warps=1)
            torch.testing.assert_close(y.cpu(),x.cumsum(0,dtype=torch.int32)-x)
            assert int(t.item())==int(x.sum())
            result["passed"].append(n)
            (a.output/f"{n}.ttgir").write_text(kernel.asm["ttgir"])
    except Exception as exc:
        result["error"] = str(exc)[:1200]
        raise
    finally:
        (a.output/"scan.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
