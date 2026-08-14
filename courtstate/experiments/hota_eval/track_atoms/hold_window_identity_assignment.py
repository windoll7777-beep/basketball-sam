"""Hold earliest window identities; do not mint IDs after an unmatched gap."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HeldAtom:
    window_id: str
    atom_id: str  # e.g. late2-3
    identity_id: str | None
    status: str
    advisory_only: bool = True


@dataclass(frozen=True)
class HoldAssignment:
    atoms: tuple[HeldAtom, ...]
    minted_identities: tuple[str, ...]
    pending_unlinked_atoms: tuple[str, ...]
    advisory_only: bool = True
    identity_assignment_allowed: bool = False


def assign_held_window_identities(
    window_atoms: dict[str, tuple[str, ...]],
    linked_pairs: tuple[tuple[str, str], ...],
    *,
    window_order: tuple[str, ...],
    mint_new_identities_in: tuple[str, ...] | None = None,
) -> HoldAssignment:
    """Keep the first ID that owns an atom. Unlinked later atoms stay pending.

    ``mint_new_identities_in`` lists windows allowed to create a brand-new P-number
    for an unmatched right atom. The last window should be omitted: a lost person
    who reappears after a handoff must not receive a fresh ID.
    """
    if not window_order or set(window_atoms) != set(window_order):
        raise ValueError("window_order must match window_atoms")
    if len(window_order) != len(set(window_order)):
        raise ValueError("window ids must be unique")
    allowed_mint = set(window_order if mint_new_identities_in is None else mint_new_identities_in)
    unknown_mint = allowed_mint - set(window_order)
    if unknown_mint:
        raise ValueError("mint_new_identities_in references unknown window")
    inherit = {right: left for left, right in linked_pairs}
    reverse_count = {}
    for left, right in linked_pairs:
        reverse_count[right] = reverse_count.get(right, 0) + 1
        if left.split("-", 1)[0] not in window_atoms or right.split("-", 1)[0] not in window_atoms:
            raise ValueError("link references unknown window")
    if any(count != 1 for count in reverse_count.values()):
        raise ValueError("duplicate right assignment")

    identity_of: dict[str, str] = {}
    pending: list[str] = []
    minted: list[str] = []
    next_index = 1
    for window_id in window_order:
        atoms = window_atoms[window_id]
        if len(atoms) != len(set(atoms)):
            raise ValueError("duplicate atom id")
        for atom_id in atoms:
            parent = inherit.get(atom_id)
            if parent is not None:
                if parent not in identity_of:
                    raise ValueError(f"linked parent {parent} has no identity")
                identity_of[atom_id] = identity_of[parent]
                continue
            if window_id in allowed_mint:
                label = f"P{next_index:02d}"
                identity_of[atom_id] = label
                minted.append(label)
                next_index += 1
            else:
                pending.append(atom_id)

    held = []
    for window_id in window_order:
        for atom_id in window_atoms[window_id]:
            identity = identity_of.get(atom_id)
            held.append(
                HeldAtom(
                    window_id,
                    atom_id,
                    identity,
                    "held" if identity is not None else "pending_unlinked_after_gap",
                )
            )
    return HoldAssignment(tuple(held), tuple(minted), tuple(pending))


def identity_lookup(assignment: HoldAssignment) -> dict[str, str | None]:
    return {row.atom_id: row.identity_id for row in assignment.atoms}
