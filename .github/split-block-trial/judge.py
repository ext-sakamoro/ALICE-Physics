"""The time of every frame beside its looks: judge.py <looks> <times> -> red or green, and why."""
import sys

BAR, BUDGET, FEWEST, BESIDE, ROUNDS = 8.0, 7.84, 300, 100, 5
# a tenth more since machines differ, or the largest miss rounded up to the next twentieth: the rule of all
# weights in src/binding_api.rs
HEADROOM = 1.1
COUNTS = ("looks", "in full", "in balance", "rounds of them", "ways up", "parts of a way", "read off")


def rows(path, word):
    with open(path, encoding="utf-8") as file:
        return [line.rstrip("\n").split("\t")[1:] for line in file if line.startswith(word + "\t")]


def told(counts):
    if len(counts) != len(COUNTS):
        sys.exit(f"{counts}: not {len(COUNTS)} counts")
    return ", ".join(f"{n} {what}" for n, what in zip(counts, COUNTS))


def prices(frames, paid, reads):
    """The cheapest pair of prices (ms), one for a look and one for a contact read off, at which no frame costs
    more than it pays. What a whole frame is charged is convex in the second: it's closed in on."""
    def look(off):
        return max(0.0, max((f[0] - off * f[6]) / f[1] for f in frames))

    def whole(off):
        return look(off) * paid + off * reads

    low, high = 0.0, max((f[0] / f[6] for f in frames if f[6]), default=0.0)
    for _ in range(80):
        a, b = low + (high - low) / 3, high - (high - low) / 3
        low, high = (low, b) if whole(a) <= whole(b) else (a, high)
    off = min((0.0, low, high), key=whole)
    return look(off), off, whole(off)


def judge(looks_path, times_path):
    paid, reads = {}, {}
    for substeps, n, off, _ in rows(looks_path, "paid"):
        paid[int(substeps)], reads[int(substeps)] = int(n), int(off)
    looks = {tuple(r[:5]): r[5:] for r in rows(looks_path, "looks")}
    groups, reds = {}, []
    for r in rows(times_path, "time"):
        name, held, state, times = tuple(r[:5]), r[5], r[6], [float(t) for t in r[7:]]
        if len(times) != ROUNDS:
            sys.exit(f"{name}: {len(times)} times")
        if name not in looks or looks[name][:2] != [held, state]:
            sys.exit(f"{name}: not the frame whose looks were counted")
        asked, in_full = int(looks[name][2]), int(looks[name][3])
        frame = (sorted(times)[ROUNDS // 2], asked, name, times, in_full, looks[name][2:], int(looks[name][-1]))
        groups.setdefault((int(name[1]), name[0]), []).append(frame)
    judged = sum(len(g) for g in groups.values())
    if sorted(paid) != [4, 5, 6, 8] or len(groups) != 36 or judged != len(looks):
        sys.exit(f"{len(groups)} groups, {judged} frames timed, {len(looks)} counted, paid {paid}")
    dearest = {}
    for (substeps, group), frames in groups.items():
        over = [f for f in frames if f[0] >= BAR]
        costly = [f for f in frames if f[1] + f[6] >= FEWEST]
        single = max(frames, key=lambda f: max(f[3]))
        print(
            f"{substeps} substeps, {group}: {len(frames)} frames judged, {len(costly)} of them for the price, "
            f"{sum(f[4] for f in frames)} ends searched in full | largest single time {max(single[3]):.3f} ms in "
            f"{single[2][2:]} round {single[3].index(max(single[3])) + 1} | the first round's largest "
            f"{max(f[3][0] for f in frames):.3f} ms, its very first frame {frames[0][3][0]:.3f} ms, later "
            f"{frames[0][0]:.3f} ms in the middle"
        )
        for middle, asked, name, times, _, counts, _ in sorted(frames, reverse=True)[:3]:
            each = f"{1000 * middle / asked:.2f} us a look" if asked else "no looks"
            print(f"    {middle:.3f} ms, {asked} looks, {each}, {name[2:]}: {' '.join(f'{t:.3f}' for t in times)}"
                  f" | {told(counts)}")
        for f in over:
            reds.append(f"RED TIME {f[0]:.3f} ms: {' | '.join(f[2])}")
        if not costly:
            most = max(frames, key=lambda f: f[1] + f[6])
            print(f"NONE JUDGED for the price in {group} at {substeps} substeps: the largest found is "
                  f"{most[1]} looks and {most[6]} read off over {len(frames)} frames")
            if (group, substeps) == ("off the middle", 8):
                sys.exit("the group that makes the price has no judged frame")
        few = [f for f in frames if f[1] and f[1] + f[6] >= BESIDE]
        if not costly and few:
            print(f"    its own price from {BESIDE} on, not judged: "
                  f"{HEADROOM * prices(few, paid[substeps], reads[substeps])[2]:.3f} ms over {len(few)} frames")
        dearest.setdefault(substeps, []).extend(f for f in frames if f[1] + f[6] >= BESIDE)
    for substeps in sorted(paid):
        beside = dearest[substeps]
        frames = [f for f in beside if f[1] + f[6] >= FEWEST]
        if not any(f[6] for f in frames) or any(f[1] == 0 for f in frames):
            sys.exit(f"{substeps} substeps: no frame with {FEWEST} contacts and one read off, or one without looks")
        look, off, whole = prices(frames, paid[substeps], reads[substeps])
        for f in sorted(frames, key=lambda f: f[0] / (look * f[1] + off * f[6]), reverse=True)[:5]:
            share = f[0] / (look * f[1] + off * f[6])
            print(f"dear {share:.4f} of what it pays, {f[0]:.3f} ms, {' | '.join(f[2])} | {told(f[5])}")
        from_ = [" | ".join(f[2]) for f in frames if f[0] >= 0.999999 * (look * f[1] + off * f[6])]
        whole *= HEADROOM
        line = (
            f"{whole:.3f} ms at {substeps} substeps with a tenth more, {1000 * look:.3f} us a look, {paid[substeps]} "
            f"paid, {1000 * off:.3f} us a contact read off, {reads[substeps]} paid, over {len(frames)} frames, from: "
            f"{' ; '.join(from_)}"
        )
        print("price", line)
        more = HEADROOM * prices([f for f in beside if f[1]], paid[substeps], reads[substeps])[2]
        print(f"beside it, not judged: {more:.3f} ms over the {len(beside)} frames from {BESIDE} contacts on")
        if whole > BUDGET:
            reds.append("RED PRICE " + line)
    print("\n".join(reds) or f"GREEN: {judged} frames judged, {len(groups)} groups")
    return 1 if reds else 0


if __name__ == "__main__":
    sys.exit(judge(sys.argv[1], sys.argv[2]))
