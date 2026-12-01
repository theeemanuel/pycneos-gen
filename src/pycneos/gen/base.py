"""Pieces shared by every EOS family."""


class Reject(Exception):
    """A draw was discarded. The message is a short reason key that the
    runner counts (e.g. 'mmax_below_cut', 'acausal')."""