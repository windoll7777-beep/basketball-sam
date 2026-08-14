from hold_window_identity_assignment import assign_held_window_identities, identity_lookup


def test_first_window_receives_stable_identities() -> None:
    result = assign_held_window_identities(
        {"early": ("early-1", "early-2")},
        (),
        window_order=("early",),
    )
    assert identity_lookup(result) == {"early-1": "P01", "early-2": "P02"}
    assert result.pending_unlinked_atoms == ()


def test_linked_atom_keeps_the_earliest_identity() -> None:
    result = assign_held_window_identities(
        {"early": ("early-1",), "basket": ("basket-9",)},
        (("early-1", "basket-9"),),
        window_order=("early", "basket"),
    )
    assert identity_lookup(result)["basket-9"] == "P01"


def test_unlinked_last_window_stays_pending_instead_of_minting() -> None:
    result = assign_held_window_identities(
        {
            "late1": ("late1-1", "late1-2"),
            "late2": ("late2-2", "late2-1", "late2-8"),
        },
        (("late1-1", "late2-2"),),
        window_order=("late1", "late2"),
        mint_new_identities_in=("late1",),
    )
    lookup = identity_lookup(result)
    assert lookup["late1-1"] == "P01"
    assert lookup["late2-2"] == "P01"
    assert lookup["late2-1"] is None
    assert lookup["late2-8"] is None
    assert result.pending_unlinked_atoms == ("late2-1", "late2-8")
    assert "P14" not in result.minted_identities
    assert "P15" not in result.minted_identities


def test_earlier_windows_may_still_mint_new_people() -> None:
    result = assign_held_window_identities(
        {"early": ("early-1",), "basket": ("basket-1", "basket-11")},
        (("early-1", "basket-1"),),
        window_order=("early", "basket"),
        mint_new_identities_in=("early", "basket"),
    )
    lookup = identity_lookup(result)
    assert lookup["basket-1"] == "P01"
    assert lookup["basket-11"] == "P02"


def test_duplicate_right_link_is_rejected() -> None:
    try:
        assign_held_window_identities(
            {"a": ("a-1", "a-2"), "b": ("b-1",)},
            (("a-1", "b-1"), ("a-2", "b-1")),
            window_order=("a", "b"),
        )
    except ValueError as error:
        assert "duplicate right" in str(error)
    else:
        raise AssertionError("two left atoms cannot keep the same right atom")
