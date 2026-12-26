"""Apply storage and timing changes to a sealed structured thermal deck."""

from ansys_simulation_agent.apdl_platform_smp.surface import checkpoint_commands, need, num


ROLLING = "p2rolling"
ASSIGNED = ("rth", "full", "esav", "osav", "emat")
CLOCKS = ("M0", "M1", "F1", "L1", "A0", "A1", "S0", "S1", "E0", "E1")


def clock(label):
    return f"*GET,P2{label},ACTIVE,0,TIME,WALL"


def inject(lines, match, *extra, after=False):
    need(lines.count(match) == 1, f"Ambiguous signed APDL command: {match}")
    at = lines.index(match) + int(after)
    lines[at:at] = extra


def write_clock_file(name, labels):
    lines = [f"*CFOPEN,{name},txt"]
    for start in range(0, len(labels), 5):
        fields = labels[start:start+5]
        lines.extend(("*VWRITE," + ",".join("P2" + label for label in fields),
                      f"({len(fields)}E25.16)"))
    return (*lines, "*CFCLOS")


def setup_deck(source, compact):
    lines = list(source)
    at = lines.index("/INPUT,model,inp")
    need(lines[at+1].startswith("/INPUT,film") and lines[-1].startswith("TIME,"),
         "Expected the sealed model, film and time records")
    inject(lines, "/INPUT,model,inp", clock("M0"))
    inject(lines, "/INPUT,model,inp", clock("M1"), after=True)
    film = next(line for line in lines if line.startswith("/INPUT,film"))
    inject(lines, film, clock("F1"), after=True)
    if compact:
        inject(lines, "ANTYPE,TRANS", "RESCONTROL,,NONE", after=True)
    lines.append(clock("L1"))
    return lines


def pre_deck(source, tag):
    lines = list(source)
    inject(lines, f"*CFOPEN,pre{tag},flag", clock("A0"))
    lines.append(clock("A1"))
    return lines


def solve_deck(source, dt, compact, checkpoint):
    lines = list(source)
    need(lines == ["SOLVE", "*GET,CONVOK,ACTIVE,0,SOLU,CNVG", "FINISH", "SAVE", "/POST1", "SET,LAST"],
         "Unexpected sealed SOLVE sequence")
    inject(lines, "SOLVE", clock("S0"))
    inject(lines, "SOLVE", "*GET,P2NPROC,ACTIVE,0,NPROC,CURR")
    inject(lines, "SOLVE", clock("S1"), after=True)
    if compact and not checkpoint:
        lines.remove("SAVE")
    if compact:
        inject(lines, "SET,LAST", f"FILE,{ROLLING},rth")
    lines += ["*GET,P2SETS,ACTIVE,0,SET,NSET", "*GET,P2TIME,ACTIVE,0,SET,TIME",
              "*IF,P2SETS,NE,1,THEN", "*MSG,FATAL", "BATCH_NATIVE_RESULT_SET_MISMATCH", "*ENDIF",
              f"P2TDIF=ABS(P2TIME-{num(dt)})", f"*IF,P2TDIF,GT,{num(float(dt)*1e-10)},THEN",
              "*MSG,FATAL", "BATCH_NATIVE_RESULT_CLOCK_MISMATCH", "*ENDIF", clock("E0")]
    return lines


def post_deck(source, tag, compact, checkpoint):
    lines = list(source)
    copies = list(checkpoint_commands(tag))
    if copies[1] in lines:
        start = lines.index(copies[1]) - 1
        need(lines[start:start+len(copies)] == copies, f"Incomplete frozen checkpoint at {tag}")
        del lines[start:start+len(copies)]
    marker = f"*CFOPEN,post{tag},flag"
    if checkpoint:
        if compact:
            copies[2] = f"/COPY,{ROLLING},rth,,check{tag},rth,,2"
        inject(lines, marker, *copies)
    inject(lines, marker, clock("E1"), *write_clock_file(f"clock{tag}", (*CLOCKS, "NPROC")))
    lines += [clock("P1"), *write_clock_file(f"wait{tag}", ("E1", "P1"))]
    return lines


def master_deck(tags, end, compact):
    prefix = [f"/ASSIGN,{ext},{ROLLING},{ext}" for ext in ASSIGNED] if compact else []
    sequence = [f"/INPUT,{phase}{tag},inp" for tag in tags
                for phase in ("setup", "pre", "solve", "post")]
    return prefix + sequence + ["FINISH", "*CFOPEN,batch_done,flag", "*VWRITE",
                                f"('BATCH_JOB_DONE_{end}')", "*CFCLOS"]
