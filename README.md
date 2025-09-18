for pos, cand in fill_mask("The future of [MASK] will be bright."):
    print(f"[pos={pos}]", ", ".join([f"{t}:{s:.2f}" for t,s in cand]))

! ! !
if you want to test other sentence's filling effect, just open the filled_mask.py, and change the string  above , in fill mask().
And you can also adjust the position and amounts of [MASK]
! ! !