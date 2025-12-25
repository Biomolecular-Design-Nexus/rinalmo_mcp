"""
RNA Alphabet class - inlined from repo/RiNALMo/rinalmo/data/alphabet.py and constants.py

This is a minimal version of the RiNALMo alphabet with only essential functionality.
"""

from typing import List

# RNA tokens (inlined from constants.py)
ADENINE_TKN  = 'A'
CYTOSINE_TKN = 'C'
URACIL_TKN   = 'U'
GUANINE_TKN  = 'G'
THYMINE_TKN  = 'T'
INOSINE_TKN  = 'I'
ANY_NUCLEOTIDE_TKN = 'N'

# Special tokens
CLS_TKN  = "<cls>"
PAD_TKN  = "<pad>"
EOS_TKN  = "<eos>"
UNK_TKN  = "<unk>"
MASK_TKN = "<mask>"

# Standard RNA tokens (from FASTA format)
RNA_TOKENS = [ADENINE_TKN, CYTOSINE_TKN, GUANINE_TKN, THYMINE_TKN, INOSINE_TKN,
              "R", "Y", "K", "M", "S", "W", "B", "D", "H", "V", ANY_NUCLEOTIDE_TKN, "-"]


class Alphabet:
    """
    RNA sequence alphabet for tokenization.

    Simplified from repo/RiNALMo/rinalmo/data/alphabet.py
    """

    def __init__(
        self,
        standard_tkns: List[str] = None,
        special_tkns: List[str] = None,
    ):
        if standard_tkns is None:
            standard_tkns = RNA_TOKENS
        if special_tkns is None:
            special_tkns = [CLS_TKN, PAD_TKN, EOS_TKN, UNK_TKN, MASK_TKN]

        self.standard_tkns = standard_tkns
        self.special_tkns = special_tkns

        self.idx_to_tkn = special_tkns + standard_tkns
        self.tkn_to_idx = {t: i for i, t in enumerate(self.idx_to_tkn)}

        self.cls_idx = self.tkn_to_idx[CLS_TKN]
        self.eos_idx = self.tkn_to_idx[EOS_TKN]
        self.unk_idx = self.tkn_to_idx[UNK_TKN]
        self.pad_idx = self.tkn_to_idx[PAD_TKN]
        self.mask_idx = self.tkn_to_idx[MASK_TKN]

    def __len__(self):
        return len(self.idx_to_tkn)

    def get_tkn(self, idx):
        return self.idx_to_tkn[idx]

    def get_idx(self, tkn):
        return self.tkn_to_idx.get(tkn, self.unk_idx)

    def encode(self, seq: str, pad_to_len: int = -1):
        """Encode RNA sequence to token indices."""
        seq = seq.upper()
        # Replace uracil tokens with thymine tokens
        seq = seq.replace(URACIL_TKN, THYMINE_TKN)

        encoded_seq = [self.cls_idx] + [self.get_idx(tkn) for tkn in seq] + [self.eos_idx]

        if len(encoded_seq) < pad_to_len:
            encoded_seq = encoded_seq + (pad_to_len - len(encoded_seq)) * [self.pad_idx]

        return encoded_seq

    def batch_tokenize(self, seqs: List[str]):
        """Tokenize a batch of sequences with padding."""
        max_len = max(len(seq) for seq in seqs)
        max_len += 2  # CLS and EOS

        tokenized_seqs = []
        for seq in seqs:
            encoded_seq = self.encode(seq, pad_to_len=max_len)
            tokenized_seqs.append(encoded_seq)

        return tokenized_seqs