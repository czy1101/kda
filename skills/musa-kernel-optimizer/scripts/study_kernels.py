"""Reference workloads for the bounded S5000 study."""
import triton
import triton.language as tl


@triton.jit
def gemm(A,B,C,N:tl.constexpr,T:tl.constexpr):
    i = tl.program_id(0)*T+tl.arange(0,T)
    j = tl.program_id(1)*T+tl.arange(0,T)
    acc = tl.full((T,T),0,tl.float32)
    for k in range(tl.cdiv(N,32)):
        t = k*32+tl.arange(0,32)
        a = tl.load(A+i[:,None]*N+t[None,:],(i[:,None]<N)&(t[None,:]<N),0.)
        b = tl.load(B+t[:,None]*N+j[None,:],(t[:,None]<N)&(j[None,:]<N),0.)
        acc += tl.dot(a,b)
    tl.store(C+i[:,None]*N+j[None,:],acc,(i[:,None]<N)&(j[None,:]<N))


@triton.jit
def copy_kernel(X,Y,N:tl.constexpr,S:tl.constexpr,T:tl.constexpr):
    i = tl.program_id(0)*T+tl.arange(0,T)
    tl.store(Y+i,tl.load(X+i*S,i<N,0.),i<N)


@triton.jit
def softmax(X,Y,N:tl.constexpr,T:tl.constexpr):
    i = tl.arange(0,T)
    offset = tl.program_id(0)*N+i
    x = tl.load(X+offset,i<N,-float("inf"))
    e = tl.exp(x-tl.max(x,0))
    tl.store(Y+offset,e/tl.sum(e,0),i<N)


@triton.jit
def transfer(X,Y,N:tl.constexpr,DESC:tl.constexpr):
    i = tl.program_id(0)*32
    j = tl.program_id(1)*32
    offsets = (i+tl.arange(0,32))[:,None]*N+(j+tl.arange(0,32))[None,:]
    if DESC:
        desc = tl.make_tensor_descriptor(X,shape=[N,N],strides=[N,1],block_shape=[32,32])
        values = desc.load([i,j])
    else:
        values = tl.load(X+offsets)
    tl.store(Y+offsets,values)
