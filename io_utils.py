def parse_sets_from_file(file):
    """
    - Single empty line → new trajectory
    - Double empty line → new set
    Returns: List[ Set ], Set = List[ Trajectory ]
    """
    sets = []
    current_set = []
    current_traj = []
    empty_count = 0

    for line in file:
        line = line.strip()
        if not line:
            empty_count += 1
            if current_traj:
                current_set.append(current_traj)
                current_traj = []
            if empty_count == 2:
                if current_set:
                    sets.append(current_set)
                current_set = []
                empty_count = 0
            continue

        empty_count = 0
        lon, lat = map(float, line.split())
        current_traj.append((lat, lon))

    if current_traj:
        current_set.append(current_traj)
    if current_set:
        sets.append(current_set)

    return sets
