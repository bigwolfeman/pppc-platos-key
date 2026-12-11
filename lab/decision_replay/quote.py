"""Read-only Lor VM quote. It cannot provision or extend a VM."""

import argparse
import json
import subprocess
from decimal import ROUND_CEILING, Decimal


def quote(limits, billing, gpu, minutes, cap):
    if not 0 < minutes <= 60 or not Decimal(0) < cap <= Decimal(5):
        raise ValueError("pilot: one VM for at most 60 minutes, cap at most $5")
    (backend,) = [b for b in limits["backends"] if b["backend"] == "VM_BACKEND_GPU"]
    prices = backend["prices"]
    (card,) = [Decimal(g["usd_per_gpu_hour"]) for g in prices["gpus"] if g["type"] == gpu]
    hourly = (
        card
        + 4 * Decimal(prices["usd_per_vcpu_hour"])
        + 32 * Decimal(prices["usd_per_gib_hour"])
        + 512 * Decimal(prices["usd_per_disk_gib_hour"])
    )
    maximum = (hourly * minutes / 60).quantize(Decimal(".01"), rounding=ROUND_CEILING)
    balance = Decimal(billing["compute_balance_usd"])
    if not balance.is_finite() or not hourly.is_finite() or hourly <= 0 or maximum > min(cap, balance):
        raise ValueError(f"stop: balance ${balance}, VM estimate ${maximum}, ceiling ${cap}")
    return {
        "gpu": gpu,
        "cards": 1,
        "vcpu": 4,
        "ram_gib": 32,
        "minutes": minutes,
        "hourly_usd": str(hourly),
        "max_usd_rounded_up": str(maximum),
        "balance_snapshot_usd": str(balance),
        "approved": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="L40S")
    parser.add_argument("--minutes", type=int, default=60)
    parser.add_argument("--cap", type=Decimal, default=Decimal(3))
    a = parser.parse_args()
    live = json.loads(subprocess.check_output(["lor", "vm", "limits", "--json"]))
    funds = json.loads(subprocess.check_output(["lor", "billing", "get"]))
    print(json.dumps(quote(live, funds, a.gpu, a.minutes, a.cap), indent=2))
