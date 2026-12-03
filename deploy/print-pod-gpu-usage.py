#!/usr/bin/env python3

import argparse
import json
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

ENDPOINT = "https://thanos.nrp-nautilus.io/api/v1/query"
NAMESPACE = "environmental-analytics-group-usra"
JOB = "lunarscout-70south-indexed"


def running_pods() -> list[str]:
    result = subprocess.run(
        [
            "kubectl", "get", "pods",
            "-n", NAMESPACE,
            "-l", f"job-name={JOB}",
            "--field-selector=status.phase=Running",
            "-o", "json",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return sorted(pod["metadata"]["name"] for pod in json.loads(result.stdout)["items"])


def gpu_usage(pod: str, minutes: int, end_time: float) -> float | None:
    query = (
        "avg by (pod) (avg by (pod, gpu) (avg_over_time("
        f'DCGM_FI_DEV_GPU_UTIL{{namespace="{NAMESPACE}",pod="{pod}"}}'
        f"[{minutes}m])))"
    )
    params = urlencode({"query": query, "time": end_time})
    with urlopen(f"{ENDPOINT}?{params}", timeout=20) as response:
        payload = json.load(response)

    if payload["status"] != "success":
        raise ValueError(payload.get("error", "Thanos query failed"))

    results = payload["data"]["result"]
    return float(results[0]["value"][1]) if results else None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Print average GPU utilization per LunarScout pod."
    )
    parser.add_argument(
        "minutes", nargs="?", type=int, default=1,
        help="averaging window in minutes (default: 1)",
    )
    args = parser.parse_args()
    if args.minutes < 1:
        parser.error("minutes must be a positive integer")

    try:
        pods = running_pods()
    except subprocess.CalledProcessError as error:
        print(error.stderr.strip() or str(error), file=sys.stderr)
        return 1
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError) as error:
        print(f"Could not discover running pods: {error}", file=sys.stderr)
        return 1
    if not pods:
        print(f"No running pods found for {JOB} in {NAMESPACE}.", file=sys.stderr)
        return 0

    end_time = time.time()
    width = max(len(pod) for pod in pods)
    failed = False
    print(f"{'pod_name':<{width}}  {'usage_percentage':>16}")
    for pod in pods:
        try:
            usage = gpu_usage(pod, args.minutes, end_time)
            display = f"{usage:.1f}%" if usage is not None else "N/A"
        except (URLError, TimeoutError, ValueError, KeyError) as error:
            print(f"{pod}: {error}", file=sys.stderr)
            display = "ERROR"
            failed = True
        print(f"{pod:<{width}}  {display:>16}")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
