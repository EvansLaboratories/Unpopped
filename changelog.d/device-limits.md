kind: `DeviceLimits` and `check_device_limits`, a fit check from what any device reports
---
`capability::DeviceLimits` holds the per-axis block maximum, the threads per block, the shared bytes per block and the
subgroup size range, all of which a Vulkan device reports (`TargetCapabilities::from_queried` also asks for per-SM figures
it does not). `kernel_interface::check_device_limits` checks a kernel against it and returns a `DeviceFit`, or a
`DeviceLimitError` naming the first limit that fails. Grid and cluster limits are not checked. Additive.
