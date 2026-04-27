import torch
import triton
import triton.language as tl

DEVICE = torch.device(f"cuda:{torch.cuda.current_device()}")


@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    PID = tl.program_id(axis=0)

    block_start = PID * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    mask = offsets < n_elements

    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)

    # x = tl.load(x_ptr + offsets)
    # y = tl.load(y_ptr + offsets)
    output = x + y
    tl.store(output_ptr + offsets, output)


def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    output = torch.empty_like(x)

    assert x.device == DEVICE and y.device == DEVICE

    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)

    add_kernel[grid](
        x,
        y,
        output,
        n_elements,
        BLOCK_SIZE=1024,
    )

    return output

def test_add_kernel(size: int, atol=1e-3, rtol=1e-3, device=DEVICE):

    torch.manual_seed(0)
    x = torch.randn(size, device=device)
    y = torch.randn(size, device=device)

    z_tri = add(x, y)
    z_pt = x + y

    torch.testing.assert_close(z_tri, z_pt, atol=atol, rtol=rtol)
    print("pass")


@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=["size"],
        x_vals=[2**i for i in range(12,28,1)],
        x_log=True,
        line_arg="provider",
        line_vals=["triton", "torch"],
        line_names=["Triton", "PyTorch"],
        styles=[("blue", "-"), ("red", "-")],
        ylabel="GB/s",
        plot_name="add-comparison",
        args={},
    )
)

def benchmark(size, provider):

    x = torch.randn(size, device=DEVICE)
    y = torch.randn(size, device=DEVICE)

    quantiles = [0.5, 0.05, 0.95]

    if provider == "torch":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: x + y, quantiles=quantiles)

    if provider == "triton":
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: add(x, y), quantiles=quantiles)

    gdps = lambda ms: 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    
    return gdps(ms), gdps(max_ms), gdps(min_ms)




if __name__ == "__main__":
    test_add_kernel(1024)
    test_add_kernel(2048)
    test_add_kernel(98432)

    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--benchmark":
        benchmark.run(save_path=".", show_plots=True, print_data=True)