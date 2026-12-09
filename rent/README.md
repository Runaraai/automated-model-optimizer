# Hold-mode rentals

A rented Vast card becomes a temporary host for amo by running a runara-bench job whose only step
waits for `/root/STOP`. runara-bench keeps every guardrail (label `claude-bench`, spend cap, credit
floor, one instance at a time, `max_hours` watchdog, destroy in `finally`). While it holds, amo drives
the box over ssh like any host. `touch /root/STOP` on the box ends the job; the runner then destroys
the instance and records the cost.

    python3 -m runara_bench run --job <this dir>/<job>.json            # dry run: offer + worst case
    python3 -m runara_bench run --job <this dir>/<job>.json --execute  # in the background; its log prints
                                                                       # "ssh ready via <name> <host>:<port>"
Then add a temporary entry to hosts/hosts.yaml (owner: claude-bench, docker: false: Vast instances are
containers and cannot run Docker) with that host/port and key ~/.ssh/id_ed25519_vastai, and remove it
when the runner has destroyed the instance.
