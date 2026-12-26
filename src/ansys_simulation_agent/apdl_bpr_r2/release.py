from ansys_simulation_agent.apdl_platform_smp.surface import need
def quiet_setup(original, tag):
    lines = original.splitlines(keepends=True)
    newline = lines[0][len(lines[0].rstrip(b"\r\n")):]
    words = [line.removesuffix(newline) for line in lines]
    need(newline in (b"\r\n", b"\n") and all(line.endswith(newline) for line in lines),
         "Invalid input record termination")
    model = words.index(b"/INPUT,model,inp")
    tunif = words.index(f"/INPUT,tunif{tag},inp".encode("ascii"))
    seed = words.index(f"/INPUT,seed{tag},inp".encode("ascii"))
    clocks = [i for i, line in enumerate(words) if line.startswith(b"TIME,")]
    need(words[model - 2:model] == [b"/CONFIG,RESUPREC,0", f"/FILNAME,s{tag},1".encode("ascii")]
         and words[model + 1].startswith(b"/INPUT,film") and words[model + 2] == b"FINISH"
         and model + 2 < tunif < seed and clocks == [len(words) - 1]
         and all(line.startswith(b"SFE,") and b",6,HFLUX,0," in line for line in words[seed + 1:clocks[0]])
         and not {b"/NOPR", b"/GOPR"}.intersection(words), f"Unexpected setup print control at {tag}")
    output = []
    for index, line in enumerate(lines):
        if index in (model, tunif, seed):
            output.append(b"/NOPR" + newline)
        if index in (model + 2, tunif + 1, clocks[0]):
            output.append(b"/GOPR" + newline)
        output.append(line)
    new = b"".join(output)
    need(b"".join(line for line in new.splitlines(keepends=True)
                  if line.removesuffix(newline) not in (b"/NOPR", b"/GOPR")) == original,
         "Echo controls changed a scientific command")
    return new
