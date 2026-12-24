def viterbi(emissions: list[list[float]], tokens: list[int], blank: int = 0) -> list[int]:

    states = [blank]
    for tok in tokens:
        states.append(tok)
        states.append(blank)

    state_ct = len(states)
    time_ct = len(emissions)
    neg_inf = -float("inf")
    adv = [bytearray(state_ct) for _ in range(time_ct)]

    prev = [neg_inf] * state_ct
    prev[0] = emissions[0][states[0]]
    prev[1] = emissions[0][states[1]]

    for t in range(1, time_ct):
        cur = [neg_inf] * state_ct
        for c in range(state_ct):
            stay = prev[c]
            oneleft = prev[c - 1] if c >= 1 else neg_inf
            can_skip = c >= 2 and states[c] != blank and states[c] != states[c - 2]
            twoleft = prev[c - 2] if can_skip else neg_inf

            if twoleft > stay and twoleft >= oneleft:
                adv[t][c] = 2
                best = twoleft
            elif oneleft > stay:
                adv[t][c] = 1
                best = oneleft
            else:
                best = stay

            cur[c] = best + emissions[t][states[c]]
        prev = cur

    j = state_ct - 1
    if prev[j - 1] > prev[j]:
        j -= 1

    result = []
    for t in range(time_ct - 1, -1, -1):
        result.append(j // 2 if j % 2 else -1)
        j -= adv[t][j]

    return result[::-1]
