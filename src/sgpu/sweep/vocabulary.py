"""Words shared by the sweep stages, the stored records and the store's CHECK constraints."""

PLANNED = "planned"
SKIPPED = "skipped"
DONE = "done"
FAILED = "failed"

STATUSES = (PLANNED, DONE, SKIPPED, FAILED)
ACTIONS = ("kill", "email")

NOTIFIABLE = (PLANNED, DONE)
NO_SECOND_SOURCE = "no second source for the CPU time"

SELECTED = "selected"
ATTEMPTED = "attempted"
CONFIRMED = "confirmed"

SENDING = "sending"
UNKNOWN = "unknown"
MAYBE_SENT = (SENDING, UNKNOWN)

DECIDED = "decided"
KILLED = "killed"
WASTEFUL = "wasteful"
GPU_WASTEFUL = "gpu-wasteful"
CPU_WASTEFUL = "cpu-wasteful"
NOTIFY = (DECIDED, KILLED, WASTEFUL, GPU_WASTEFUL, CPU_WASTEFUL)

WARNINGS = (WASTEFUL, GPU_WASTEFUL, CPU_WASTEFUL)

LABELS = (WASTEFUL, GPU_WASTEFUL, CPU_WASTEFUL)
QUALIFIER = {WASTEFUL: "qualified", GPU_WASTEFUL: "gpu_qualified", CPU_WASTEFUL: "cpu_qualified"}

KIND_CPU = "cpu"
KIND_GPU = "gpu"
CPU_IDLE_BELOW = 0.5
LABEL_KIND = {WASTEFUL: KIND_GPU, GPU_WASTEFUL: KIND_GPU, CPU_WASTEFUL: KIND_CPU}
CLASSES = (("cpu-good", KIND_CPU), ("cpu-bad", KIND_CPU), (CPU_WASTEFUL, LABEL_KIND[CPU_WASTEFUL]),
           ("gpu-good", KIND_GPU), ("gpu-bad", KIND_GPU), (GPU_WASTEFUL, LABEL_KIND[GPU_WASTEFUL]),
           ("good", KIND_GPU), ("bad", KIND_GPU), (WASTEFUL, LABEL_KIND[WASTEFUL]))

IDLE_ALL = "all"
IDLE_ANY = "any"
IDLE_RULES = (IDLE_ALL, IDLE_ANY)
