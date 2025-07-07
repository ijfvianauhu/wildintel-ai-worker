import torch
import sys
import platform
from rich import print


def test_platform():
    print("[bold blue]Platform Information:[/bold blue]")
    print(f"Python version: {sys.version}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"Platform: {platform.platform()}")

    # Test CUDA availability
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        print("\n[bold green]CUDA is available![/bold green]")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")

        # Test CUDA tensor operations
        try:
            x = torch.randn(100, 100).cuda()
            y = torch.randn(100, 100).cuda()
            z = torch.matmul(x, y)
            print("[green]✓ CUDA tensor operations successful[/green]")
        except Exception as e:
            print(f"[red]✗ CUDA tensor operations failed: {e}[/red]")
    else:
        print("\n[yellow]CUDA is not available[/yellow]")

    # Test MPS (Apple Silicon) availability
    mps_available = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
    if mps_available:
        print(
            "\n[bold green]MPS (Metal Performance Shaders) is available![/bold green]"
        )

        # Test MPS tensor operations
        try:
            x = torch.randn(100, 100).to("mps")
            y = torch.randn(100, 100).to("mps")
            z = torch.matmul(x, y)
            print("[green]✓ MPS tensor operations successful[/green]")
        except Exception as e:
            print(f"[red]✗ MPS tensor operations failed: {e}[/red]")
    else:
        print("\n[yellow]MPS is not available[/yellow]")

    # Test CPU tensor operations
    try:
        x = torch.randn(100, 100)
        y = torch.randn(100, 100)
        z = torch.matmul(x, y)
        print("\n[green]✓ CPU tensor operations successful[/green]")
    except Exception as e:
        print(f"\n[red]✗ CPU tensor operations failed: {e}[/red]")


if __name__ == "__main__":
    test_platform()
