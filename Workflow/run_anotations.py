#!/usr/bin/env python3
"""Batch workflow for SigMF -> YOLO dataset preparation.

Reads a JSON config describing burst-detector steps per directory/file,
executes the detectors with the requested parameters, and (optionally)
runs the ground-truth exporter at the end.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, List, Optional

import glob

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
SCRIPTS_ROOT = PROJECT_ROOT
PYTHON = sys.executable


def discover_targets(paths: Iterable[str], globs: Iterable[str]) -> List[Path]:
    results: List[Path] = []
    for raw in paths:
        results.append((PROJECT_ROOT / raw).resolve())
    for pattern in globs:
        for match in glob.glob(str((PROJECT_ROOT / pattern))):
            results.append(Path(match).resolve())
    return results


def normalize_dataset_path(dataset: str) -> Optional[Path]:
    cleaned = dataset.strip()
    if not cleaned:
        return None
    candidate = Path(cleaned).expanduser()
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    else:
        candidate = candidate.resolve()
    return candidate


def path_matches_filter(candidate: Path, dataset_path: Path) -> bool:
    """Return True when candidate and dataset_path overlap (same or parent/child)."""
    if candidate == dataset_path:
        return True
    if dataset_path in candidate.parents:
        return True
    if candidate in dataset_path.parents:
        return True
    return False


def build_cli_args(options: dict) -> List[str]:
    cli: List[str] = []
    for key, value in options.items():
        flag = "--" + key
        if isinstance(value, bool):
            if value:
                cli.append(flag)
        elif isinstance(value, (list, tuple)):
            cli.append(flag)
            cli.extend(str(v) for v in value)
        else:
            cli.extend([flag, str(value)])
    return cli


def run_command(script: str, targets: List[Path], options: dict, dry_run: bool) -> dict:
    """Run a command and return timing metrics."""
    script_path = SCRIPTS_ROOT / script
    if not script_path.exists():
        raise FileNotFoundError(f"Detector script not found: {script}")
    base_cmd = [PYTHON, str(script_path)]
    base_cmd.extend(str(p) for p in targets)
    base_cmd.extend(build_cli_args(options))
    if dry_run:
        print("[DRY-RUN]", " ".join(base_cmd))
        return {"script": script, "duration": 0.0, "targets": len(targets)}
    
    print("Running:", " ".join(base_cmd))
    start_time = time.time()
    result = subprocess.run(base_cmd, check=True)
    duration = time.time() - start_time
    
    return {
        "script": script,
        "duration": duration,
        "targets": len(targets),
        "command": " ".join(base_cmd)
    }


def run_tasks(input_path: str, config_path: Path, dry_run: bool) -> None:
    config = json.loads(config_path.read_text())
    tasks = config.get("tasks", [])

    # Timing metrics collection
    all_metrics = []
    total_start_time = time.time()

    dataset_path = normalize_dataset_path(input_path)

    for task in tasks:
        name = task.get("name", "unnamed")

        paths = task.get("paths", [])
        globs_patterns = task.get("globs", [])

        targets = discover_targets(paths, globs_patterns)

        if dataset_path is not None:
            # Determine if this task should run based on dataset filter
            explicit_paths = [(PROJECT_ROOT / p).resolve() for p in paths]
            matches_dataset = any(path_matches_filter(candidate, dataset_path) for candidate in explicit_paths)

            if not matches_dataset and targets:
                matches_dataset = any(path_matches_filter(target, dataset_path) for target in targets)

            if not matches_dataset:
                continue

        print(f"\n=== Task: {name} ===")
        
        if not targets:
            print(f"No targets matched for task '{name}'. Skipping.")
            continue
            
        steps = task.get("steps", [])
        if not steps:
            print(f"Task '{name}' has no steps. Skipping.")
            continue
        
        # Task-level metrics
        task_start_time = time.time()
        task_metrics = {
            "task_name": name,
            "targets_count": len(targets),
            "steps_count": len(steps),
            "step_metrics": [],
            "total_task_time": 0.0
        }
        
        for step_idx, step in enumerate(steps):
            detector = step["detector"]
            options = step.get("args", {})
            
            print(f"  Step {step_idx + 1}: {detector}")
            step_start = time.time()
            
            step_metrics = run_command(detector, targets, options, dry_run=dry_run)
            step_duration = time.time() - step_start
            step_metrics["step_index"] = step_idx + 1
            step_metrics["step_duration"] = step_duration
            
            task_metrics["step_metrics"].append(step_metrics)
            
            print(f"    Completed in {step_duration:.2f}s")
            print(f"    - Script: {detector}")
            print(f"    - Targets: {step_metrics['targets']}")
            print(f"    - Duration: {step_duration:.2f}s")
        
        task_duration = time.time() - task_start_time
        task_metrics["total_task_time"] = task_duration
        all_metrics.append(task_metrics)
        
        print(f"  Task '{name}' completed in {task_duration:.2f}s")
    
    total_time = time.time() - total_start_time
    
    # Calculate overall metrics
    total_tasks = len(all_metrics)
    total_steps = sum(len(task["step_metrics"]) for task in all_metrics)
    total_targets = sum(task["targets_count"] for task in all_metrics)
    
    # Calculate averages
    avg_task_time = sum(task["total_task_time"] for task in all_metrics) / max(total_tasks, 1)
    avg_step_time = sum(step["step_duration"] for task in all_metrics for step in task["step_metrics"]) / max(total_steps, 1)
    
    # Script performance analysis
    script_performance = {}
    for task in all_metrics:
        for step in task["step_metrics"]:
            script = step["script"]
            if script not in script_performance:
                script_performance[script] = {"count": 0, "total_time": 0.0, "targets": 0}
            script_performance[script]["count"] += 1
            script_performance[script]["total_time"] += step["step_duration"]
            script_performance[script]["targets"] += step["targets"]
    
    return {
        "total_time": total_time,
        "total_tasks": total_tasks,
        "total_steps": total_steps,
        "total_targets": total_targets,
        "avg_task_time": avg_task_time,
        "avg_step_time": avg_step_time,
        "task_metrics": all_metrics,
        "script_performance": script_performance
    }


def run_ground_truth(args) -> dict:
    """Run ground truth generation and return timing metrics."""
    script = SCRIPT_DIR / "sigmf_groundtruth_dataset.py"
    cmd = [PYTHON, str(script)]
    cmd.extend(args.dataset)
    cmd.extend(["--output", args.output])
    if args.class_file:
        cmd.extend(["--class-file", args.class_file])
    if args.window is not None:
        cmd.extend(["--window", str(args.window)])
    if args.step is not None:
        cmd.extend(["--step", str(args.step)])
    if args.rbw is not None:
        cmd.extend(["--rbw", str(args.rbw)])
    if args.navg is not None:
        cmd.extend(["--navg", str(args.navg)])
    if args.avg_kernel is not None:
        cmd.extend(["--avg-kernel", args.avg_kernel])
    if args.dynamic_range is not None:
        cmd.extend(["--dynamic-range", str(args.dynamic_range)])
    if args.dry_run:
        print("[DRY-RUN]", " ".join(cmd))
        return {"script": "sigmf_groundtruth_dataset.py", "duration": 0.0, "datasets": len(args.dataset)}
    
    print("\n=== Generating ground truth ===")
    print("Running:", " ".join(cmd))
    start_time = time.time()
    result = subprocess.run(cmd, check=True)
    duration = time.time() - start_time
    
    return {
        "script": "sigmf_groundtruth_dataset.py",
        "duration": duration,
        "datasets": len(args.dataset),
        "command": " ".join(cmd)
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Automate burst detection and labeling workflow")
    parser.add_argument("--config", default=str(SCRIPT_DIR / "workflow_config.json"), help="Path to JSON workflow config")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--dataset", default=[""], nargs="+", help="Optional dataset paths to pass to ground-truth exporter")
    parser.add_argument("--output", help="Output directory for ground truth")
    parser.add_argument("--class-file", help="Class list file for ground truth exporter")
    parser.add_argument("--window", type=float, default=0.0, help="Window length (s) for ground truth exporter")
    parser.add_argument("--step", type=float, default=0.0, help="Step (s) for ground truth exporter")
    parser.add_argument("--rbw", type=float, help="RBW for ground truth exporter")
    parser.add_argument("--navg", type=int, help="Number of averaging passes")
    parser.add_argument("--avg-kernel", help="Averaging kernel as 'time,freq'")
    parser.add_argument("--dynamic-range", type=float, help="Dynamic range in dB")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    # Run annotation tasks with timing
    print("=== Starting Annotation Workflow ===")
    task_metrics = run_tasks(args.dataset[0], config_path, dry_run=args.dry_run)

    ground_truth_metrics = None
    if args.dataset and args.output:
        print("\n=== Starting Ground Truth Generation ===")
        ground_truth_metrics = run_ground_truth(args)
    
    # Calculate total workflow time
    total_workflow_time = task_metrics["total_time"]
    if ground_truth_metrics:
        total_workflow_time += ground_truth_metrics["duration"]
    
    # Save comprehensive metrics
    output_dir = Path(args.output) if args.output else Path("outputs/workflow_metrics")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "workflow_metrics.txt"
    
    with open(metrics_file, 'w') as f:
        f.write("=== Annotation Workflow Processing Metrics ===\n\n")
        f.write(f"Total workflow time: {total_workflow_time:.2f} seconds\n")
        f.write(f"Total tasks processed: {task_metrics['total_tasks']}\n")
        f.write(f"Total steps executed: {task_metrics['total_steps']}\n")
        f.write(f"Total targets processed: {task_metrics['total_targets']}\n\n")
        
        f.write("=== Overall Averages ===\n")
        f.write(f"Average time per task: {task_metrics['avg_task_time']:.2f} seconds\n")
        f.write(f"Average time per step: {task_metrics['avg_step_time']:.2f} seconds\n\n")
        
        f.write("=== Script Performance Analysis ===\n")
        for script, perf in task_metrics["script_performance"].items():
            avg_time = perf["total_time"] / max(perf["count"], 1)
            f.write(f"{script}:\n")
            f.write(f"  Executions: {perf['count']}\n")
            f.write(f"  Total time: {perf['total_time']:.2f}s\n")
            f.write(f"  Average time: {avg_time:.2f}s per execution\n")
            f.write(f"  Total targets: {perf['targets']}\n")
            f.write(f"  Time per target: {perf['total_time']/max(perf['targets'], 1):.2f}s\n\n")
        
        f.write("=== Per-Task Details ===\n")
        for task in task_metrics["task_metrics"]:
            f.write(f"\nTask: {task['task_name']}\n")
            f.write(f"  Targets: {task['targets_count']}\n")
            f.write(f"  Steps: {task['steps_count']}\n")
            f.write(f"  Total time: {task['total_task_time']:.2f}s\n")
            f.write(f"  Average time per target: {task['total_task_time']/max(task['targets_count'], 1):.2f}s\n")
            f.write(f"  Steps:\n")
            for step in task["step_metrics"]:
                f.write(f"    {step['step_index']}. {step['script']}: {step['step_duration']:.2f}s ({step['targets']} targets)\n")
        
        if ground_truth_metrics:
            f.write(f"\n=== Ground Truth Generation ===\n")
            f.write(f"Script: {ground_truth_metrics['script']}\n")
            f.write(f"Duration: {ground_truth_metrics['duration']:.2f}s\n")
            f.write(f"Datasets: {ground_truth_metrics['datasets']}\n")
            f.write(f"Command: {ground_truth_metrics['command']}\n")
    
    # Print summary
    print(f"\n=== Workflow Complete ===")
    print(f"Total workflow time: {total_workflow_time:.2f}s")
    print(f"Tasks processed: {task_metrics['total_tasks']}")
    print(f"Steps executed: {task_metrics['total_steps']}")
    print(f"Targets processed: {task_metrics['total_targets']}")
    print(f"Average time per task: {task_metrics['avg_task_time']:.2f}s")
    print(f"Average time per step: {task_metrics['avg_step_time']:.2f}s")
    
    if ground_truth_metrics:
        print(f"Ground truth generation: {ground_truth_metrics['duration']:.2f}s")
    
    print(f"Metrics saved to: {metrics_file}")
    
    # Print script performance summary
    print(f"\n=== Script Performance Summary ===")
    for script, perf in task_metrics["script_performance"].items():
        avg_time = perf["total_time"] / max(perf["count"], 1)
        print(f"{script}: {perf['count']} executions, {perf['total_time']:.2f}s total, {avg_time:.2f}s avg")


if __name__ == "__main__":
    main()
