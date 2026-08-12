# Methodology Audit

No material flaw requiring rerunning Stage 2 was found. Two limitations were identified and are reflected in the manuscript.

Timing boundaries: CPU operation, GPU resident kernel-only, and GPU end-to-end are separated. CuPy stream synchronization occurs after kernel launches and before stopping timers. End-to-end includes H2D transfer, GPU computation, and D2H transfer; it also includes GPU output allocation inside the end-to-end path, which is documented as part of the offload path measured by the prototype.

Datatype and equivalence: CPU and GPU use `float32` inputs. SAXPY uses equivalent multiply/add operations. Matrix multiplication uses NumPy `matmul` and CuPy `matmul`, with tolerance `rtol=1e-3, atol=1e-2`.

Threading: NumPy/OpenBLAS default was 16 threads, but Stage 2 primary results use explicit 8-thread BLAS control. A 1-thread matrix sensitivity run shows CPU-thread choice strongly affects crossover location.

Statistics: Each timing configuration uses warmups and 20 timed repetitions. Medians and IQRs are reported. Five complete matrix end-to-end crossover sessions support stability estimates and bootstrap median intervals. Repeated sessions are sequential on one Windows laptop, so they are independent runs in the practical sense but not independent hardware platforms.

Risks: Windows scheduling, background GPU graphics use, thermal/frequency variation, and nonmonotonic GEMM performance near algorithmic thresholds may affect local boundary estimates. Claims are therefore phrased as machine-specific and empirical.
