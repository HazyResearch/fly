import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires the CUDA Triton kernel")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_causal_log_softmax_backward(dtype):
    # Call the kernel's autograd function directly to avoid the PyTorch fallback.
    from src.ops.triton.softmax import _softmax_triton

    x = torch.linspace(-1, 1, 2 * 7 * 11, device="cuda", dtype=dtype).reshape(2, 7, 11)
    x.requires_grad_()
    masked = torch.ones_like(x, dtype=torch.bool).triu(1)
    grad_out = torch.ones_like(x).masked_fill(masked, 0)
    out = _softmax_triton.apply(x, None, True, True, "qk")
    (actual,) = torch.autograd.grad(out, x, grad_out)

    ref = torch.log_softmax(x.float().masked_fill(masked, float("-inf")), dim=-1)
    (expected,) = torch.autograd.grad(ref, x, grad_out.float())
    assert torch.count_nonzero(actual[masked]) == 0
    tol = 3e-3 if dtype == torch.float16 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
