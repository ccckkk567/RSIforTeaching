# seua100 ALFWorld

The prepared checkout is /mnt/data2/cjk/rsiforteaching/code. The alfworld-controller environment uses Python 3.12 and reads the existing controller-cpu packages through its site-packages .pth file. Keep both environments in place. The dedicated environment adds ALFWorld 0.4.2, TextWorld 1.6.2 and Fast Downward 20.6.4. The inference and training wrappers use the existing x86 GPU environments. The Teacher uses Tinker. Local metrics are enabled and SwanLab reporting follows the site's disabled setting.

## Storage

On this host /home/cjk shares the NVMe system filesystem. Both /mnt/data and /mnt/data2 are rotational disks. Keep the 64/32 native games under ~/data/alfworld/json_2.1.1. Both deployments read the original Qwen snapshots directly from /mnt/data/share/models. Treat those shared files as read-only. Active trajectories, step-wise SFT input, temporary files, and compilation caches use the NVMe. Ray has a short per-model temporary path under ~/.rsi-ray. Keep bulk downloads and environments on /mnt/data2. Avoid filling the NVMe system partition.

For the two prepared runs, each NVMe run directory has a checkpoints symlink to its counterpart under /mnt/data2/cjk/rsiforteaching/outputs. This places the growing series of Megatron saves and HF exports on the capacity disk. Preserve those links on resume. Inspect free space with df -h "$HOME" /mnt/data2 before starting a run.

## Starting an experiment

From the checkout, with TINKER_API_KEY set in the current shell, use the size and GPU index assigned to you. For example, if GPU 3 is assigned:

~~~bash
bash scripts/seua100/run-alfworld.sh 0.8B 3
~~~

Use 4B for the other model and add --resume to continue an existing run. Add --resume-training if resuming interrupted training with a saved Megatron iteration. No GPU is selected automatically. Preparing the controller and staging data does not start an experiment.
