-- One result row per device and CUDA Graph launch in the first measured batch.
-- Change RL2_MEASURED_BATCH_1 to RL2_MEASURED_BATCH_2 to repeat the check.
WITH batch_window AS (
    SELECT n.start, n.end
    FROM NVTX_EVENTS AS n
    LEFT JOIN StringIds AS s ON s.id = n.textId
    WHERE COALESCE(n.text, s.value) = 'RL2_MEASURED_BATCH_1'
),
launches AS (
    SELECT r.start AS launch_ns, r.correlationId
    FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
    JOIN StringIds AS s ON s.id = r.nameId
    JOIN batch_window AS w ON r.start >= w.start AND r.start < w.end
    WHERE s.value LIKE 'cudaGraphLaunch%'
),
per_device_launch AS (
    SELECT k.deviceId,
           l.launch_ns,
           l.correlationId,
           MIN(k.start) AS first_kernel_ns,
           MAX(k.end) AS last_kernel_ns,
           COUNT(*) AS graph_kernels,
           SUM(CASE WHEN n.value LIKE 'nccl%' THEN 1 ELSE 0 END) AS nccl_kernels
    FROM launches AS l
    JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k ON k.correlationId = l.correlationId
    LEFT JOIN StringIds AS n ON n.id = k.shortName
    WHERE COALESCE(k.graphNodeId, 0) <> 0
    GROUP BY k.deviceId, l.launch_ns, l.correlationId
)
SELECT ROW_NUMBER() OVER (PARTITION BY deviceId ORDER BY launch_ns) AS decode_step,
       deviceId,
       correlationId,
       first_kernel_ns,
       last_kernel_ns,
       ROUND((last_kernel_ns - first_kernel_ns) / 1e6, 3) AS gpu_span_ms,
       graph_kernels,
       nccl_kernels
FROM per_device_launch
ORDER BY decode_step, deviceId;
