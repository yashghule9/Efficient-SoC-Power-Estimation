#!/usr/bin/env python3
"""PACE's custom tokenizer (paper Sec. III-B.1): turns a transaction-level
(instruction-level) trace into a sequence of discrete tokens a seq2seq
model can consume.

Decodes raw RV32IM instruction words directly (rather than parsing
disassembly text, which varies in format across tools) -- opcode/funct3/
funct7 give the mnemonic, rd/rs1/rs2 give per-instruction-format register
tokens, and immediates/addresses are emitted as individual hex-digit
tokens (paper: "splitting each address or value into individual
hexadecimal digits, thereby avoiding an exponential increase in
vocabulary size"). Each instruction (transaction) ends with <EOT>; each
window of transactions ends with <EOW>.

This covers the full RV32IM ISA, not just what our microbenchmarks
happen to use -- matches the paper's "as specified in the ISA" framing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

IMM_HEX_DIGITS = 8  # 32-bit immediates/addresses, sign-extended, as 8 hex digits

SPECIAL_TOKENS = ["<PAD>", "<EOT>", "<EOW>"]
HEX_TOKENS = [f"hex_{d}" for d in "0123456789abcdef"]
REG_TOKENS = [f"reg_x{n}" for n in range(32)]

# RV32IM mnemonics this tokenizer can decode.
OPCODE_TOKENS = [
    "op_lui", "op_auipc", "op_jal", "op_jalr",
    "op_beq", "op_bne", "op_blt", "op_bge", "op_bltu", "op_bgeu",
    "op_lb", "op_lh", "op_lw", "op_lbu", "op_lhu",
    "op_sb", "op_sh", "op_sw",
    "op_addi", "op_slti", "op_sltiu", "op_xori", "op_ori", "op_andi",
    "op_slli", "op_srli", "op_srai",
    "op_add", "op_sub", "op_sll", "op_slt", "op_sltu", "op_xor", "op_srl", "op_sra", "op_or", "op_and",
    "op_fence", "op_ecall", "op_ebreak",
    "op_mul", "op_mulh", "op_mulhsu", "op_mulhu", "op_div", "op_divu", "op_rem", "op_remu",
    "op_illegal",
]

VOCAB = SPECIAL_TOKENS + OPCODE_TOKENS + REG_TOKENS + HEX_TOKENS
TOKEN_TO_ID = {t: i for i, t in enumerate(VOCAB)}


def sign_extend(value, bits):
    sign_bit = 1 << (bits - 1)
    return (value & (sign_bit - 1)) - (value & sign_bit)


@dataclass
class DecodedInsn:
    mnemonic: str
    rd: int | None = None
    rs1: int | None = None
    rs2: int | None = None
    imm: int | None = None


def decode(word: int) -> DecodedInsn:
    """Decode one 32-bit RV32IM instruction word."""
    opcode = word & 0x7F
    rd = (word >> 7) & 0x1F
    funct3 = (word >> 12) & 0x7
    rs1 = (word >> 15) & 0x1F
    rs2 = (word >> 20) & 0x1F
    funct7 = (word >> 25) & 0x7F

    imm_i = sign_extend(word >> 20, 12)
    imm_s = sign_extend(((word >> 25) << 5) | ((word >> 7) & 0x1F), 12)
    imm_b = sign_extend(
        (((word >> 31) & 1) << 12) | (((word >> 7) & 1) << 11) |
        (((word >> 25) & 0x3F) << 5) | (((word >> 8) & 0xF) << 1), 13)
    imm_u = word & 0xFFFFF000
    imm_j = sign_extend(
        (((word >> 31) & 1) << 20) | (((word >> 12) & 0xFF) << 12) |
        (((word >> 20) & 1) << 11) | (((word >> 21) & 0x3FF) << 1), 21)

    if opcode == 0x37:
        return DecodedInsn("op_lui", rd=rd, imm=imm_u)
    if opcode == 0x17:
        return DecodedInsn("op_auipc", rd=rd, imm=imm_u)
    if opcode == 0x6F:
        return DecodedInsn("op_jal", rd=rd, imm=imm_j)
    if opcode == 0x67:
        return DecodedInsn("op_jalr", rd=rd, rs1=rs1, imm=imm_i)
    if opcode == 0x63:
        branch = {0: "op_beq", 1: "op_bne", 4: "op_blt", 5: "op_bge", 6: "op_bltu", 7: "op_bgeu"}
        return DecodedInsn(branch.get(funct3, "op_illegal"), rs1=rs1, rs2=rs2, imm=imm_b)
    if opcode == 0x03:
        load = {0: "op_lb", 1: "op_lh", 2: "op_lw", 4: "op_lbu", 5: "op_lhu"}
        return DecodedInsn(load.get(funct3, "op_illegal"), rd=rd, rs1=rs1, imm=imm_i)
    if opcode == 0x23:
        store = {0: "op_sb", 1: "op_sh", 2: "op_sw"}
        return DecodedInsn(store.get(funct3, "op_illegal"), rs1=rs1, rs2=rs2, imm=imm_s)
    if opcode == 0x13:
        if funct3 == 1:
            return DecodedInsn("op_slli", rd=rd, rs1=rs1, imm=word >> 20 & 0x1F)
        if funct3 == 5:
            m = "op_srai" if funct7 & 0x20 else "op_srli"
            return DecodedInsn(m, rd=rd, rs1=rs1, imm=word >> 20 & 0x1F)
        alu = {0: "op_addi", 2: "op_slti", 3: "op_sltiu", 4: "op_xori", 6: "op_ori", 7: "op_andi"}
        return DecodedInsn(alu.get(funct3, "op_illegal"), rd=rd, rs1=rs1, imm=imm_i)
    if opcode == 0x33:
        if funct7 == 0x01:
            muldiv = {0: "op_mul", 1: "op_mulh", 2: "op_mulhsu", 3: "op_mulhu",
                      4: "op_div", 5: "op_divu", 6: "op_rem", 7: "op_remu"}
            return DecodedInsn(muldiv.get(funct3, "op_illegal"), rd=rd, rs1=rs1, rs2=rs2)
        alu = {0: "op_sub" if funct7 & 0x20 else "op_add", 1: "op_sll", 2: "op_slt", 3: "op_sltu",
               4: "op_xor", 5: "op_sra" if funct7 & 0x20 else "op_srl", 6: "op_or", 7: "op_and"}
        return DecodedInsn(alu.get(funct3, "op_illegal"), rd=rd, rs1=rs1, rs2=rs2)
    if opcode == 0x0F:
        return DecodedInsn("op_fence")
    if opcode == 0x73:
        return DecodedInsn("op_ebreak" if word == 0x00100073 else "op_ecall")
    return DecodedInsn("op_illegal")


def imm_tokens(value: int) -> list[str]:
    unsigned = value & ((1 << (IMM_HEX_DIGITS * 4)) - 1)
    hexstr = f"{unsigned:0{IMM_HEX_DIGITS}x}"
    return [f"hex_{c}" for c in hexstr]


def tokenize_instruction(word: int) -> list[str]:
    """One decoded instruction -> its token sequence, ending in <EOT>.
    Field order is fixed per instruction (opcode, rd, rs1, rs2, imm) so
    the model can learn positional role without separate rd/rs1/rs2
    token namespaces -- matches how the paper's example (Fig. 3) lists
    C_Type / Opcode / register / immediate fields in a fixed layout.
    """
    d = decode(word)
    toks = [d.mnemonic]
    if d.rd is not None:
        toks.append(f"reg_x{d.rd}")
    if d.rs1 is not None:
        toks.append(f"reg_x{d.rs1}")
    if d.rs2 is not None:
        toks.append(f"reg_x{d.rs2}")
    if d.imm is not None:
        toks.extend(imm_tokens(d.imm))
    toks.append("<EOT>")
    return toks


def tokenize_window(words: list[int]) -> list[str]:
    """A window of Nw transactions -> flat token sequence, ending <EOW>."""
    toks: list[str] = []
    for w in words:
        toks.extend(tokenize_instruction(w))
    toks.append("<EOW>")
    return toks


def encode(tokens: list[str]) -> list[int]:
    return [TOKEN_TO_ID[t] for t in tokens]


if __name__ == "__main__":
    # smoke test: a few hand-picked encodings
    examples = {
        0x00050793: "addi a5, a0, 0",   # I-type ALU
        0x00c000ef: "jal ra, 12",       # J-type
        0x00a7a023: "sw a0, 0(a5)",     # S-type
        0x02b717b3: "mulh a5, a4, a1",  # R-type M-extension
    }
    for word, note in examples.items():
        toks = tokenize_instruction(word)
        print(f"0x{word:08x} ({note:22s}) -> {toks}")
    print(f"\nvocab size: {len(VOCAB)}")
