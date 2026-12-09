#!/usr/bin/env python3
"""
Duck Code (duck) v0.3 - A Safe Systems & AI Programming Language Compiler & Runner
Features:
  - Clean syntax with static types (i64, f64, bool, str, Buffer, Tensor, &/&mut refs)
  - Immutable by default (`let` vs `let mut`)
  - Ownership & Move semantics (`Buffer` & `Tensor` cannot be used after move -> caught at compile time!)
  - Borrowing (`&Buffer`, `&mut Buffer`, `&Tensor`, `&mut Tensor`) & bounds-checked indexing (`buf[i]`, `t[r, c]`)
  - Built-in AI/Math Tensor operations (`tensor`, `matmul`, `add_bias`, `relu`, `dot`)
  - Automatic deterministic memory cleanup (RAII-style free, no GC)
  - Native compilation via GCC/Clang (C99 backend) + built-in Duck VM fallback (works without GCC!)

Usage:
  python duck_compiler.py <source.duck> --run          # Type/safety check + run directly
  python duck_compiler.py <source.duck> [out_binary]   # Compile to native binary (falls back to VM if no GCC/Clang)
"""

import os
import re
import sys
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, List, Dict, Optional, Set, Tuple


# ==========================================
# 1. LEXER
# ==========================================

TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("FLOAT",   r"\d+\.\d+"),
    ("INT",     r"\d+"),
    ("STRING",  r'"[^"\n]*"'),
    ("ARROW",   r"->"),
    ("EQ",      r"=="),
    ("NEQ",     r"!="),
    ("LTE",     r"<="),
    ("GTE",     r">="),
    ("ASSIGN",  r"="),
    ("LT",      r"<"),
    ("GT",      r">"),
    ("PLUS",    r"\+"),
    ("MINUS",   r"-"),
    ("STAR",    r"\*"),
    ("SLASH",   r"/"),
    ("LPAREN",   r"\("),
    ("RPAREN",   r"\)"),
    ("LBRACE",   r"\{"),
    ("RBRACE",   r"\}"),
    ("LBRACKET", r"\["),
    ("RBRACKET", r"\]"),
    ("AMP",      r"&"),
    ("COLON",    r":"),
    ("COMMA",    r","),
    ("SEMI",     r";"),
    ("DOT",      r"\."),
    ("IDENT",    r"[A-Za-z_][A-Za-z0-9_]*"),
    ("NEWLINE", r"\n"),
    ("SKIP",    r"[ \t\r]+"),
    ("MISMATCH", r"."),
]

KEYWORDS = {"fn", "struct", "let", "mut", "return", "if", "else", "while", "true", "false", "print"}

@dataclass
class Token:
    kind: str
    value: str
    line: int

def tokenize(code: str) -> List[Token]:
    tok_regex = "|".join(f"(?P<{name}>{pattern})" for name, pattern in TOKEN_SPEC)
    tokens: List[Token] = []
    line = 1
    for mo in re.finditer(tok_regex, code):
        kind = mo.lastgroup
        value = mo.group()
        if kind == "NEWLINE":
            line += 1
        elif kind in ("SKIP", "COMMENT"):
            continue
        elif kind == "MISMATCH":
            raise SyntaxError(f"Line {line}: Unexpected character {value!r}")
        else:
            if kind == "IDENT" and value in KEYWORDS:
                kind = value.upper()
            tokens.append(Token(kind, value, line))
    tokens.append(Token("EOF", "", line))
    return tokens


# ==========================================
# 2. AST NODES
# ==========================================

@dataclass
class Program:
    structs: List["StructDecl"]
    functions: List["FuncDecl"]

@dataclass
class StructDecl:
    name: str
    fields: List[Tuple[str, str]]
    line: int

@dataclass
class FuncDecl:
    name: str
    params: List[Tuple[str, str]]
    ret_type: str
    body: List["Stmt"]
    line: int

class Stmt: pass

@dataclass
class LetStmt(Stmt):
    name: str
    mutable: bool
    var_type: str
    expr: "Expr"
    line: int

@dataclass
class AssignStmt(Stmt):
    name: str
    expr: "Expr"
    line: int

@dataclass
class IndexAssignStmt(Stmt):
    target: "Expr"
    indices: List["Expr"]
    expr: "Expr"
    line: int

@dataclass
class FieldAssignStmt(Stmt):
    obj: "Expr"
    field: str
    expr: "Expr"
    line: int

@dataclass
class ReturnStmt(Stmt):
    expr: Optional["Expr"]
    line: int

@dataclass
class PrintStmt(Stmt):
    expr: "Expr"
    line: int

@dataclass
class IfStmt(Stmt):
    cond: "Expr"
    then_body: List[Stmt]
    else_body: List[Stmt]
    line: int

@dataclass
class WhileStmt(Stmt):
    cond: "Expr"
    body: List[Stmt]
    line: int

@dataclass
class ExprStmt(Stmt):
    expr: "Expr"
    line: int

class Expr: pass

@dataclass
class Literal(Expr):
    value: str
    lit_type: str
    line: int

@dataclass
class VarExpr(Expr):
    name: str
    line: int

@dataclass
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr
    line: int

@dataclass
class UnaryOp(Expr):
    op: str
    operand: Expr
    line: int

@dataclass
class BorrowExpr(Expr):
    target: Expr
    mutable: bool
    line: int

@dataclass
class IndexExpr(Expr):
    target: Expr
    indices: List[Expr]
    line: int

@dataclass
class FieldExpr(Expr):
    target: Expr
    field: str
    line: int

@dataclass
class StructLitExpr(Expr):
    name: str
    fields: List[Tuple[str, Expr]]
    line: int

@dataclass
class CallExpr(Expr):
    name: str
    args: List[Expr]
    line: int


# ==========================================
# 3. PARSER
# ==========================================

class Parser:
    def __init__(self, tokens: List[Token]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> Token:
        return self.tokens[self.pos]

    def advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, kind: str) -> Token:
        tok = self.peek()
        if tok.kind != kind:
            raise SyntaxError(f"Line {tok.line}: Expected {kind}, got {tok.kind} ({tok.value!r})")
        return self.advance()

    def parse_program(self) -> Program:
        structs: List[StructDecl] = []
        funcs: List[FuncDecl] = []
        while self.peek().kind != "EOF":
            if self.peek().kind == "STRUCT":
                structs.append(self.parse_struct())
            else:
                funcs.append(self.parse_func())
        return Program(structs, funcs)

    def parse_struct(self) -> StructDecl:
        st_tok = self.expect("STRUCT")
        name = self.expect("IDENT").value
        self.expect("LBRACE")
        fields: List[Tuple[str, str]] = []
        while self.peek().kind != "RBRACE":
            if self.peek().kind == "EOF":
                raise SyntaxError("Unexpected EOF inside struct declaration")
            f_name = self.expect("IDENT").value
            self.expect("COLON")
            f_type = self.parse_type()
            fields.append((f_name, f_type))
            if self.peek().kind == "COMMA":
                self.advance()
        self.expect("RBRACE")
        return StructDecl(name, fields, st_tok.line)

    def parse_type(self) -> str:
        if self.peek().kind == "AMP":
            self.advance()
            if self.peek().kind == "MUT":
                self.advance()
                base = self.expect("IDENT").value
                return f"&mut {base}"
            base = self.expect("IDENT").value
            return f"&{base}"
        return self.expect("IDENT").value

    def parse_func(self) -> FuncDecl:
        fn_tok = self.expect("FN")
        name = self.expect("IDENT").value
        self.expect("LPAREN")
        params = []
        if self.peek().kind != "RPAREN":
            while True:
                p_name = self.expect("IDENT").value
                self.expect("COLON")
                p_type = self.parse_type()
                params.append((p_name, p_type))
                if self.peek().kind == "COMMA":
                    self.advance()
                else:
                    break
        self.expect("RPAREN")
        ret_type = "void"
        if self.peek().kind == "ARROW":
            self.advance()
            ret_type = self.parse_type()
        body = self.parse_block()
        return FuncDecl(name, params, ret_type, body, fn_tok.line)

    def parse_block(self) -> List[Stmt]:
        self.expect("LBRACE")
        stmts = []
        while self.peek().kind != "RBRACE":
            if self.peek().kind == "EOF":
                raise SyntaxError("Unexpected EOF inside block")
            stmts.append(self.parse_stmt())
        self.expect("RBRACE")
        return stmts

    def parse_stmt(self) -> Stmt:
        tok = self.peek()
        if tok.kind == "LET":
            self.advance()
            mutable = False
            if self.peek().kind == "MUT":
                self.advance()
                mutable = True
            name = self.expect("IDENT").value
            self.expect("COLON")
            var_type = self.parse_type()
            self.expect("ASSIGN")
            expr = self.parse_expr()
            if self.peek().kind == "SEMI":
                self.advance()
            return LetStmt(name, mutable, var_type, expr, tok.line)
        elif tok.kind == "RETURN":
            self.advance()
            expr = None
            if self.peek().kind not in ("RBRACE", "SEMI"):
                expr = self.parse_expr()
            if self.peek().kind == "SEMI":
                self.advance()
            return ReturnStmt(expr, tok.line)
        elif tok.kind == "PRINT":
            self.advance()
            self.expect("LPAREN")
            expr = self.parse_expr()
            self.expect("RPAREN")
            if self.peek().kind == "SEMI":
                self.advance()
            return PrintStmt(expr, tok.line)
        elif tok.kind == "IF":
            self.advance()
            cond = self.parse_expr()
            then_body = self.parse_block()
            else_body = []
            if self.peek().kind == "ELSE":
                self.advance()
                else_body = self.parse_block()
            return IfStmt(cond, then_body, else_body, tok.line)
        elif tok.kind == "WHILE":
            self.advance()
            cond = self.parse_expr()
            body = self.parse_block()
            return WhileStmt(cond, body, tok.line)
        else:
            expr = self.parse_expr()
            if self.peek().kind == "ASSIGN":
                self.advance()
                rhs = self.parse_expr()
                if self.peek().kind == "SEMI":
                    self.advance()
                if isinstance(expr, VarExpr):
                    return AssignStmt(expr.name, rhs, tok.line)
                if isinstance(expr, FieldExpr):
                    return FieldAssignStmt(expr.target, expr.field, rhs, tok.line)
                if isinstance(expr, IndexExpr):
                    return IndexAssignStmt(expr.target, expr.indices, rhs, tok.line)
                raise SyntaxError(f"Line {tok.line}: Invalid assignment target")
            if self.peek().kind == "SEMI":
                self.advance()
            return ExprStmt(expr, tok.line)

    def parse_expr(self) -> Expr:
        return self.parse_comparison()

    def parse_comparison(self) -> Expr:
        expr = self.parse_term()
        while self.peek().kind in ("EQ", "NEQ", "LT", "GT", "LTE", "GTE"):
            op = self.advance().value
            right = self.parse_term()
            expr = BinOp(op, expr, right, self.peek().line)
        return expr

    def parse_term(self) -> Expr:
        expr = self.parse_factor()
        while self.peek().kind in ("PLUS", "MINUS"):
            op = self.advance().value
            right = self.parse_factor()
            expr = BinOp(op, expr, right, self.peek().line)
        return expr

    def parse_factor(self) -> Expr:
        expr = self.parse_unary()
        while self.peek().kind in ("STAR", "SLASH"):
            op = self.advance().value
            right = self.parse_unary()
            expr = BinOp(op, expr, right, self.peek().line)
        return expr

    def parse_unary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "MINUS":
            self.advance()
            operand = self.parse_unary()
            return UnaryOp("-", operand, tok.line)
        if tok.kind == "AMP":
            self.advance()
            mutable = False
            if self.peek().kind == "MUT":
                self.advance()
                mutable = True
            target = self.parse_postfix()
            return BorrowExpr(target, mutable, tok.line)
        return self.parse_postfix()

    def parse_postfix(self) -> Expr:
        expr = self.parse_primary()
        while self.peek().kind in ("LBRACKET", "DOT"):
            tok = self.advance()
            if tok.kind == "LBRACKET":
                indices = [self.parse_expr()]
                while self.peek().kind == "COMMA":
                    self.advance()
                    indices.append(self.parse_expr())
                self.expect("RBRACKET")
                expr = IndexExpr(expr, indices, tok.line)
            else:
                field = self.expect("IDENT").value
                expr = FieldExpr(expr, field, tok.line)
        return expr

    def parse_primary(self) -> Expr:
        tok = self.peek()
        if tok.kind == "INT":
            self.advance()
            return Literal(tok.value, "i64", tok.line)
        elif tok.kind == "FLOAT":
            self.advance()
            return Literal(tok.value, "f64", tok.line)
        elif tok.kind == "STRING":
            self.advance()
            return Literal(tok.value, "str", tok.line)
        elif tok.kind in ("TRUE", "FALSE"):
            self.advance()
            return Literal(tok.value, "bool", tok.line)
        elif tok.kind == "IDENT":
            name = self.advance().value
            if self.peek().kind == "LPAREN":
                self.advance()
                args = []
                if self.peek().kind != "RPAREN":
                    while True:
                        args.append(self.parse_expr())
                        if self.peek().kind == "COMMA":
                            self.advance()
                        else:
                            break
                self.expect("RPAREN")
                return CallExpr(name, args, tok.line)
            elif (
                self.peek().kind == "LBRACE"
                and self.pos + 2 < len(self.tokens)
                and self.tokens[self.pos + 1].kind == "IDENT"
                and self.tokens[self.pos + 2].kind == "COLON"
            ):
                self.advance()
                fields: List[Tuple[str, Expr]] = []
                while self.peek().kind != "RBRACE":
                    if self.peek().kind == "EOF":
                        raise SyntaxError("Unexpected EOF inside struct literal")
                    f_name = self.expect("IDENT").value
                    self.expect("COLON")
                    f_val = self.parse_expr()
                    fields.append((f_name, f_val))
                    if self.peek().kind == "COMMA":
                        self.advance()
                self.expect("RBRACE")
                return StructLitExpr(name, fields, tok.line)
            return VarExpr(name, tok.line)
        elif tok.kind == "LPAREN":
            self.advance()
            expr = self.parse_expr()
            self.expect("RPAREN")
            return expr
        raise SyntaxError(f"Line {tok.line}: Unexpected token {tok.kind} ({tok.value!r})")


# ==========================================
# 4. TYPE & SAFETY CHECKER (Ownership + Immutability)
# ==========================================

class SafetyError(Exception):
    pass

VALID_TYPES = {
    "i64", "f64", "bool", "str",
    "Buffer", "&Buffer", "&mut Buffer",
    "Tensor", "&Tensor", "&mut Tensor",
    "void",
}
OWNED_TYPES = {"Buffer", "Tensor"}  # Non-copyable types: assigning or passing them MOVES ownership!

@dataclass
class VarInfo:
    var_type: str
    mutable: bool
    moved: bool = False

class TypeSafetyChecker:
    def __init__(self, program: Program):
        self.program = program
        self.valid_types: Set[str] = set(VALID_TYPES)
        self.owned_types: Set[str] = set(OWNED_TYPES)
        self.structs: Dict[str, Dict[str, str]] = {}
        self.struct_fields: Dict[str, List[Tuple[str, str]]] = {}

        for st in program.structs:
            if st.name in self.structs or st.name in self.valid_types:
                raise SafetyError(f"Line {st.line}: Duplicate or reserved struct name '{st.name}'")
            self.structs[st.name] = {}
            self.struct_fields[st.name] = st.fields
            self.valid_types.update({st.name, f"&{st.name}", f"&mut {st.name}"})

        for st in program.structs:
            seen_fields: Set[str] = set()
            for fname, ftype in st.fields:
                if fname in seen_fields:
                    raise SafetyError(f"Line {st.line}: Duplicate field '{fname}' in struct '{st.name}'")
                if ftype not in self.valid_types or ftype == "void":
                    raise SafetyError(f"Line {st.line}: Invalid field type '{ftype}' for '{st.name}.{fname}'")
                seen_fields.add(fname)
                self.structs[st.name][fname] = ftype

        changed = True
        while changed:
            changed = False
            for st in program.structs:
                if st.name not in self.owned_types:
                    if any(ftype in self.owned_types for _, ftype in st.fields):
                        self.owned_types.add(st.name)
                        changed = True

        self.funcs: Dict[str, Tuple[List[str], str]] = {
            "alloc_buf": (["i64"], "Buffer"),
            "buf_len": (["&Buffer"], "i64"),
            "tensor": (["i64", "i64"], "Tensor"),
            "t_rows": (["&Tensor"], "i64"),
            "t_cols": (["&Tensor"], "i64"),
            "dot": (["&Tensor", "&Tensor"], "f64"),
            "matmul": (["&Tensor", "&Tensor"], "Tensor"),
            "relu": (["&Tensor"], "Tensor"),
            "add_bias": (["&Tensor", "&Tensor"], "Tensor"),
            "transpose": (["&Tensor"], "Tensor"),
            "sub": (["&Tensor", "&Tensor"], "Tensor"),
            "scale": (["&Tensor", "f64"], "Tensor"),
            "mul_elem": (["&Tensor", "&Tensor"], "Tensor"),
            "relu_grad": (["&Tensor"], "Tensor"),
            "mse_loss": (["&Tensor", "&Tensor"], "f64"),
        }
        for f in program.functions:
            if f.ret_type not in self.valid_types:
                raise SafetyError(f"Line {f.line}: Unknown return type '{f.ret_type}'")
            p_types = []
            for pname, ptype in f.params:
                if ptype not in self.valid_types or ptype == "void":
                    raise SafetyError(f"Line {f.line}: Invalid parameter type '{ptype}' for '{pname}'")
                p_types.append(ptype)
            self.funcs[f.name] = (p_types, f.ret_type)

    def _types_compatible(self, expected: str, actual: str) -> bool:
        if expected == actual:
            return True
        if expected.startswith("&") and not expected.startswith("&mut "):
            return actual == f"&mut {expected[1:]}"
        return False

    def _strip_ref(self, t: str) -> str:
        if t.startswith("&mut "):
            return t[5:]
        if t.startswith("&"):
            return t[1:]
        return t

    def _check_lvalue(self, target: Expr, env: Dict[str, VarInfo], line: int) -> Tuple[str, bool]:
        if isinstance(target, VarExpr):
            if target.name not in env:
                raise SafetyError(f"Line {line}: Undefined variable '{target.name}'")
            info = env[target.name]
            if info.moved:
                raise SafetyError(f"Line {line}: Use-after-move error! Ownership of '{target.name}' was already moved.")
            if info.var_type.startswith("&mut "):
                return info.var_type, True
            if info.var_type.startswith("&"):
                return info.var_type, False
            return info.var_type, info.mutable
        if isinstance(target, FieldExpr):
            parent_t, parent_mut = self._check_lvalue(target.target, env, line)
            struct_name = self._strip_ref(parent_t)
            if struct_name not in self.structs:
                raise SafetyError(f"Line {line}: Type '{parent_t}' has no fields.")
            if target.field not in self.structs[struct_name]:
                raise SafetyError(f"Line {line}: Unknown field '{target.field}' on struct '{struct_name}'.")
            field_t = self.structs[struct_name][target.field]
            is_mut = field_t.startswith("&mut ") or (parent_mut and not field_t.startswith("&"))
            return field_t, is_mut
        raise SafetyError(f"Line {line}: Target is not a valid borrowable or mutable place.")

    def _base_container_type(self, t: str) -> Optional[str]:
        if t in ("Buffer", "&Buffer", "&mut Buffer"):
            return "Buffer"
        if t in ("Tensor", "&Tensor", "&mut Tensor"):
            return "Tensor"
        return None

    def _check_indices(self, indices: List[Expr], container_kind: str, env: Dict[str, VarInfo], line: int) -> None:
        expected_arity = 1 if container_kind == "Buffer" else 2
        if len(indices) != expected_arity:
            raise SafetyError(
                f"Line {line}: {container_kind} indexing expects {expected_arity} index(es), got {len(indices)}"
            )
        for idx_expr in indices:
            index_t = self.check_expr(idx_expr, env, move_if_owned=False)
            if index_t != "i64":
                raise SafetyError(f"Line {line}: {container_kind} index must be i64, got {index_t}")
            if (
                isinstance(idx_expr, UnaryOp)
                and idx_expr.op == "-"
                and isinstance(idx_expr.operand, Literal)
                and idx_expr.operand.lit_type == "i64"
            ):
                raise SafetyError(
                    f"Line {line}: Negative {container_kind.lower()} index '-{idx_expr.operand.value}' is not allowed."
                )

    def check(self) -> Dict[str, Set[str]]:
        if not self.program.functions:
            raise SafetyError("No functions found in source file; expected at least 'fn main()'.")
        if "main" not in self.funcs:
            raise SafetyError("Missing 'main' function; a Duck Code program must define 'fn main()'.")
        owned_vars_by_func: Dict[str, Set[str]] = {}
        for f in self.program.functions:
            env: Dict[str, VarInfo] = {}
            owned_here: Set[str] = set()
            for pname, ptype in f.params:
                env[pname] = VarInfo(ptype, mutable=False, moved=False)
                if ptype in self.owned_types:
                    owned_here.add(pname)
            self.check_block(f.body, env, f.ret_type, owned_here)
            owned_vars_by_func[f.name] = owned_here
        return owned_vars_by_func

    def check_block(self, stmts: List[Stmt], env: Dict[str, VarInfo], ret_type: str, owned_here: Set[str]):
        for s in stmts:
            if isinstance(s, LetStmt):
                if s.var_type not in self.valid_types or s.var_type == "void":
                    raise SafetyError(f"Line {s.line}: Invalid variable type '{s.var_type}'")
                expr_t = self.check_expr(s.expr, env, move_if_owned=True)
                if not self._types_compatible(s.var_type, expr_t):
                    raise SafetyError(f"Line {s.line}: Type mismatch for '{s.name}': expected {s.var_type}, got {expr_t}")
                env[s.name] = VarInfo(s.var_type, s.mutable, moved=False)
                if s.var_type in self.owned_types:
                    owned_here.add(s.name)
            elif isinstance(s, AssignStmt):
                if s.name not in env:
                    raise SafetyError(f"Line {s.line}: Undefined variable '{s.name}'")
                info = env[s.name]
                if not info.mutable:
                    raise SafetyError(f"Line {s.line}: Immutability error! Cannot reassign '{s.name}' (declare with 'let mut' to mutate).")
                expr_t = self.check_expr(s.expr, env, move_if_owned=True)
                if not self._types_compatible(info.var_type, expr_t):
                    raise SafetyError(f"Line {s.line}: Type mismatch assigning to '{s.name}': expected {info.var_type}, got {expr_t}")
                info.moved = False
            elif isinstance(s, FieldAssignStmt):
                obj_t, is_mut = self._check_lvalue(s.obj, env, s.line)
                struct_name = self._strip_ref(obj_t)
                if struct_name not in self.structs:
                    raise SafetyError(f"Line {s.line}: Type '{obj_t}' has no fields.")
                if s.field not in self.structs[struct_name]:
                    raise SafetyError(f"Line {s.line}: Unknown field '{s.field}' on struct '{struct_name}'.")
                if not is_mut:
                    raise SafetyError(f"Line {s.line}: Immutability error! Cannot mutate field '{s.field}' of immutable '{obj_t}'.")
                expected_ft = self.structs[struct_name][s.field]
                val_t = self.check_expr(s.expr, env, move_if_owned=True)
                if not self._types_compatible(expected_ft, val_t):
                    raise SafetyError(f"Line {s.line}: Field '{s.field}' type mismatch: expected {expected_ft}, got {val_t}")
            elif isinstance(s, IndexAssignStmt):
                target_t, is_mut = self._check_lvalue(s.target, env, s.line)
                kind = self._base_container_type(target_t)
                if kind is None:
                    raise SafetyError(f"Line {s.line}: Cannot index-assign into type '{target_t}'.")
                if not is_mut:
                    raise SafetyError(f"Line {s.line}: Immutability error! Cannot mutate immutable '{target_t}' (declare with 'let mut' or use '&mut').")
                self._check_indices(s.indices, kind, env, s.line)
                val_t = self.check_expr(s.expr, env, move_if_owned=False)
                expected_elem_t = "i64" if kind == "Buffer" else "f64"
                if val_t != expected_elem_t:
                    raise SafetyError(f"Line {s.line}: {kind} element must be {expected_elem_t}, got {val_t}")
            elif isinstance(s, ReturnStmt):
                if s.expr is None:
                    if ret_type != "void":
                        raise SafetyError(f"Line {s.line}: Missing return value of type {ret_type}")
                else:
                    expr_t = self.check_expr(s.expr, env, move_if_owned=True)
                    if not self._types_compatible(ret_type, expr_t):
                        raise SafetyError(f"Line {s.line}: Return type mismatch: expected {ret_type}, got {expr_t}")
            elif isinstance(s, PrintStmt):
                self.check_expr(s.expr, env, move_if_owned=False)
            elif isinstance(s, IfStmt):
                cond_t = self.check_expr(s.cond, env, move_if_owned=False)
                if cond_t != "bool":
                    raise SafetyError(f"Line {s.line}: 'if' condition must be bool, got {cond_t}")
                self.check_block(s.then_body, env.copy(), ret_type, owned_here)
                self.check_block(s.else_body, env.copy(), ret_type, owned_here)
            elif isinstance(s, WhileStmt):
                cond_t = self.check_expr(s.cond, env, move_if_owned=False)
                if cond_t != "bool":
                    raise SafetyError(f"Line {s.line}: 'while' condition must be bool, got {cond_t}")
                self.check_block(s.body, env.copy(), ret_type, owned_here)
            elif isinstance(s, ExprStmt):
                self.check_expr(s.expr, env, move_if_owned=True)

    def check_expr(self, expr: Expr, env: Dict[str, VarInfo], move_if_owned: bool) -> str:
        if isinstance(expr, Literal):
            return expr.lit_type
        elif isinstance(expr, VarExpr):
            if expr.name not in env:
                raise SafetyError(f"Line {expr.line}: Undefined variable '{expr.name}'")
            info = env[expr.name]
            if info.moved:
                raise SafetyError(f"Line {expr.line}: Use-after-move error! Ownership of '{expr.name}' was already moved.")
            if move_if_owned and info.var_type in self.owned_types:
                info.moved = True
            return info.var_type
        elif isinstance(expr, BinOp):
            lt = self.check_expr(expr.left, env, move_if_owned=False)
            rt = self.check_expr(expr.right, env, move_if_owned=False)
            if lt != rt:
                raise SafetyError(f"Line {expr.line}: Type mismatch in '{expr.op}': {lt} vs {rt}")
            if expr.op in ("==", "!=", "<", ">", "<=", ">="):
                return "bool"
            if lt not in ("i64", "f64"):
                raise SafetyError(f"Line {expr.line}: Operator '{expr.op}' not supported for {lt}")
            return lt
        elif isinstance(expr, UnaryOp):
            operand_t = self.check_expr(expr.operand, env, move_if_owned=False)
            if expr.op == "-":
                if operand_t not in ("i64", "f64"):
                    raise SafetyError(f"Line {expr.line}: Unary '-' not supported for {operand_t}")
                return operand_t
            raise SafetyError(f"Line {expr.line}: Unknown unary operator '{expr.op}'")
        elif isinstance(expr, BorrowExpr):
            target_t, is_mut = self._check_lvalue(expr.target, env, expr.line)
            if target_t not in self.owned_types and target_t not in self.structs:
                raise SafetyError(f"Line {expr.line}: Cannot borrow type '{target_t}' (only Buffer, Tensor, or structs can be borrowed).")
            if expr.mutable:
                if not is_mut:
                    raise SafetyError(f"Line {expr.line}: Mutability error! Cannot mutably borrow immutable target (declare with 'let mut' or use '&mut').")
                return f"&mut {target_t}"
            return f"&{target_t}"
        elif isinstance(expr, FieldExpr):
            target_t = self.check_expr(expr.target, env, move_if_owned=False)
            struct_name = self._strip_ref(target_t)
            if struct_name not in self.structs:
                raise SafetyError(f"Line {expr.line}: Type '{target_t}' has no fields.")
            if expr.field not in self.structs[struct_name]:
                raise SafetyError(f"Line {expr.line}: Unknown field '{expr.field}' on struct '{struct_name}'.")
            field_t = self.structs[struct_name][expr.field]
            if move_if_owned and field_t in self.owned_types:
                raise SafetyError(
                    f"Line {expr.line}: Cannot move owned field '{expr.field}' out of '{struct_name}'; borrow it instead (e.g. '&...{expr.field}')."
                )
            return field_t
        elif isinstance(expr, StructLitExpr):
            if expr.name not in self.structs:
                raise SafetyError(f"Line {expr.line}: Unknown struct '{expr.name}'")
            expected_fields = self.structs[expr.name]
            provided: Set[str] = set()
            for fname, fexpr in expr.fields:
                if fname not in expected_fields:
                    raise SafetyError(f"Line {expr.line}: Unknown field '{fname}' in struct '{expr.name}'")
                if fname in provided:
                    raise SafetyError(f"Line {expr.line}: Duplicate field '{fname}' in struct '{expr.name}' literal")
                provided.add(fname)
                actual_t = self.check_expr(fexpr, env, move_if_owned=True)
                if not self._types_compatible(expected_fields[fname], actual_t):
                    raise SafetyError(
                        f"Line {expr.line}: Field '{fname}' in '{expr.name}' expects {expected_fields[fname]}, got {actual_t}"
                    )
            missing = set(expected_fields.keys()) - provided
            if missing:
                raise SafetyError(f"Line {expr.line}: Missing fields in '{expr.name}' literal: {', '.join(sorted(missing))}")
            return expr.name
        elif isinstance(expr, IndexExpr):
            target_t = self.check_expr(expr.target, env, move_if_owned=False)
            kind = self._base_container_type(target_t)
            if kind is None:
                raise SafetyError(f"Line {expr.line}: Cannot index into type '{target_t}'")
            self._check_indices(expr.indices, kind, env, expr.line)
            return "i64" if kind == "Buffer" else "f64"
        elif isinstance(expr, CallExpr):
            if expr.name not in self.funcs:
                raise SafetyError(f"Line {expr.line}: Undefined function '{expr.name}'")
            p_types, ret_t = self.funcs[expr.name]
            if len(expr.args) != len(p_types):
                raise SafetyError(f"Line {expr.line}: '{expr.name}' expects {len(p_types)} args, got {len(expr.args)}")
            for arg, expected_t in zip(expr.args, p_types):
                actual_t = self.check_expr(arg, env, move_if_owned=True)
                if not self._types_compatible(expected_t, actual_t):
                    raise SafetyError(f"Line {expr.line}: Arg mismatch in '{expr.name}': expected {expected_t}, got {actual_t}")
            return ret_t
        raise SafetyError(f"Unknown expression: {expr}")


# ==========================================
# 5. BUILT-IN DUCK VM (Runs without GCC!)
# ==========================================

class DuckRuntimePanic(Exception):
    pass

@dataclass
class DuckBufferVal:
    data: List[int]

@dataclass
class DuckTensorVal:
    rows: int
    cols: int
    data: List[float]

@dataclass
class DuckStructVal:
    type_name: str
    fields: Dict[str, Any]

class _ReturnSignal(Exception):
    def __init__(self, value: Any):
        self.value = value

class DuckVM:
    def __init__(self, program: Program):
        self.funcs = {f.name: f for f in program.functions}

    def run(self):
        if "main" not in self.funcs:
            raise RuntimeError("No 'main' function found.")
        self.call_func("main", [])

    def call_func(self, name: str, args: List[Any]) -> Any:
        if name == "alloc_buf":
            return DuckBufferVal([0] * int(args[0]))
        if name == "buf_len":
            return len(args[0].data)
        if name == "tensor":
            r, c = int(args[0]), int(args[1])
            if r <= 0 or c <= 0:
                raise DuckRuntimePanic(f"Tensor dimensions must be positive, got ({r}x{c})")
            return DuckTensorVal(r, c, [0.0] * (r * c))
        if name == "t_rows":
            return args[0].rows
        if name == "t_cols":
            return args[0].cols
        if name == "dot":
            a, b = args[0], args[1]
            if len(a.data) != len(b.data):
                raise DuckRuntimePanic(f"dot size mismatch: ({a.rows}x{a.cols}) vs ({b.rows}x{b.cols})")
            return sum(x * y for x, y in zip(a.data, b.data))
        if name == "matmul":
            a, b = args[0], args[1]
            if a.cols != b.rows:
                raise DuckRuntimePanic(f"matmul shape mismatch: ({a.rows}x{a.cols}) * ({b.rows}x{b.cols})")
            out = [0.0] * (a.rows * b.cols)
            for i in range(a.rows):
                for k in range(a.cols):
                    aik = a.data[i * a.cols + k]
                    for j in range(b.cols):
                        out[i * b.cols + j] += aik * b.data[k * b.cols + j]
            return DuckTensorVal(a.rows, b.cols, out)
        if name == "relu":
            t = args[0]
            return DuckTensorVal(t.rows, t.cols, [x if x > 0.0 else 0.0 for x in t.data])
        if name == "add_bias":
            t, b = args[0], args[1]
            if b.rows == t.rows and b.cols == t.cols:
                return DuckTensorVal(t.rows, t.cols, [x + y for x, y in zip(t.data, b.data)])
            if b.rows == 1 and b.cols == t.cols:
                out = [0.0] * (t.rows * t.cols)
                for r in range(t.rows):
                    for c in range(t.cols):
                        out[r * t.cols + c] = t.data[r * t.cols + c] + b.data[c]
                return DuckTensorVal(t.rows, t.cols, out)
            raise DuckRuntimePanic(f"add_bias shape mismatch: ({t.rows}x{t.cols}) + ({b.rows}x{b.cols})")
        if name == "transpose":
            t = args[0]
            out = [0.0] * (t.rows * t.cols)
            for r in range(t.rows):
                for c in range(t.cols):
                    out[c * t.rows + r] = t.data[r * t.cols + c]
            return DuckTensorVal(t.cols, t.rows, out)
        if name == "sub":
            a, b = args[0], args[1]
            if a.rows != b.rows or a.cols != b.cols:
                raise DuckRuntimePanic(f"sub shape mismatch: ({a.rows}x{a.cols}) - ({b.rows}x{b.cols})")
            return DuckTensorVal(a.rows, a.cols, [x - y for x, y in zip(a.data, b.data)])
        if name == "scale":
            t, s = args[0], float(args[1])
            return DuckTensorVal(t.rows, t.cols, [x * s for x in t.data])
        if name == "mul_elem":
            a, b = args[0], args[1]
            if a.rows != b.rows or a.cols != b.cols:
                raise DuckRuntimePanic(f"mul_elem shape mismatch: ({a.rows}x{a.cols}) * ({b.rows}x{b.cols})")
            return DuckTensorVal(a.rows, a.cols, [x * y for x, y in zip(a.data, b.data)])
        if name == "relu_grad":
            t = args[0]
            return DuckTensorVal(t.rows, t.cols, [1.0 if x > 0.0 else 0.0 for x in t.data])
        if name == "mse_loss":
            pred, target = args[0], args[1]
            if pred.rows != target.rows or pred.cols != target.cols:
                raise DuckRuntimePanic(f"mse_loss shape mismatch: ({pred.rows}x{pred.cols}) vs ({target.rows}x{target.cols})")
            n = len(pred.data)
            return sum((p - t) * (p - t) for p, t in zip(pred.data, target.data)) / n
        fn = self.funcs[name]
        env: Dict[str, Any] = {p_name: val for (p_name, _), val in zip(fn.params, args)}
        try:
            self.exec_block(fn.body, env)
        except _ReturnSignal as r:
            return r.value
        return None

    def exec_block(self, stmts: List[Stmt], env: Dict[str, Any]):
        for s in stmts:
            if isinstance(s, LetStmt):
                env[s.name] = self.eval_expr(s.expr, env)
            elif isinstance(s, AssignStmt):
                env[s.name] = self.eval_expr(s.expr, env)
            elif isinstance(s, FieldAssignStmt):
                obj = self.eval_expr(s.obj, env)
                obj.fields[s.field] = self.eval_expr(s.expr, env)
            elif isinstance(s, IndexAssignStmt):
                target = self.eval_expr(s.target, env)
                val = self.eval_expr(s.expr, env)
                if isinstance(target, DuckBufferVal):
                    idx = self.eval_expr(s.indices[0], env)
                    if idx < 0 or idx >= len(target.data):
                        raise DuckRuntimePanic(f"Buffer index out of bounds: {idx} (len={len(target.data)})")
                    target.data[idx] = val
                elif isinstance(target, DuckTensorVal):
                    r = self.eval_expr(s.indices[0], env)
                    c = self.eval_expr(s.indices[1], env)
                    if r < 0 or r >= target.rows or c < 0 or c >= target.cols:
                        raise DuckRuntimePanic(f"Tensor index out of bounds: [{r}, {c}] for ({target.rows}x{target.cols})")
                    target.data[r * target.cols + c] = float(val)
            elif isinstance(s, ReturnStmt):
                val = self.eval_expr(s.expr, env) if s.expr is not None else None
                raise _ReturnSignal(val)
            elif isinstance(s, PrintStmt):
                val = self.eval_expr(s.expr, env)
                if isinstance(val, bool):
                    print("true" if val else "false")
                elif isinstance(val, DuckBufferVal):
                    print(f"Buffer(len={len(val.data)})")
                elif isinstance(val, DuckTensorVal):
                    rows_str = ", ".join(
                        "[" + ", ".join(f"{val.data[r * val.cols + c]:.4f}" for c in range(val.cols)) + "]"
                        for r in range(val.rows)
                    )
                    print(f"Tensor({val.rows}x{val.cols}): [{rows_str}]")
                elif isinstance(val, DuckStructVal):
                    fields_str = ", ".join(f"{k}: {v}" for k, v in val.fields.items())
                    print(f"{val.type_name} {{ {fields_str} }}")
                else:
                    print(val)
            elif isinstance(s, IfStmt):
                if self.eval_expr(s.cond, env):
                    self.exec_block(s.then_body, env)
                else:
                    self.exec_block(s.else_body, env)
            elif isinstance(s, WhileStmt):
                while self.eval_expr(s.cond, env):
                    self.exec_block(s.body, env)
            elif isinstance(s, ExprStmt):
                self.eval_expr(s.expr, env)

    def eval_expr(self, e: Expr, env: Dict[str, Any]) -> Any:
        if isinstance(e, Literal):
            if e.lit_type == "i64": return int(e.value)
            if e.lit_type == "f64": return float(e.value)
            if e.lit_type == "bool": return e.value == "true"
            if e.lit_type == "str": return e.value[1:-1]
        elif isinstance(e, VarExpr):
            return env[e.name]
        elif isinstance(e, BorrowExpr):
            return self.eval_expr(e.target, env)
        elif isinstance(e, FieldExpr):
            obj = self.eval_expr(e.target, env)
            return obj.fields[e.field]
        elif isinstance(e, StructLitExpr):
            return DuckStructVal(e.name, {fname: self.eval_expr(fexpr, env) for fname, fexpr in e.fields})
        elif isinstance(e, UnaryOp):
            val = self.eval_expr(e.operand, env)
            if e.op == "-":
                return -val
        elif isinstance(e, IndexExpr):
            target = self.eval_expr(e.target, env)
            if isinstance(target, DuckBufferVal):
                idx = self.eval_expr(e.indices[0], env)
                if idx < 0 or idx >= len(target.data):
                    raise DuckRuntimePanic(f"Buffer index out of bounds: {idx} (len={len(target.data)})")
                return target.data[idx]
            elif isinstance(target, DuckTensorVal):
                r = self.eval_expr(e.indices[0], env)
                c = self.eval_expr(e.indices[1], env)
                if r < 0 or r >= target.rows or c < 0 or c >= target.cols:
                    raise DuckRuntimePanic(f"Tensor index out of bounds: [{r}, {c}] for ({target.rows}x{target.cols})")
                return target.data[r * target.cols + c]
        elif isinstance(e, BinOp):
            l = self.eval_expr(e.left, env)
            r = self.eval_expr(e.right, env)
            if e.op == "+": return l + r
            if e.op == "-": return l - r
            if e.op == "*": return l * r
            if e.op == "/": return l // r if isinstance(l, int) and isinstance(r, int) else l / r
            if e.op == "==": return l == r
            if e.op == "!=": return l != r
            if e.op == "<": return l < r
            if e.op == ">": return l > r
            if e.op == "<=": return l <= r
            if e.op == ">=": return l >= r
        elif isinstance(e, CallExpr):
            args = [self.eval_expr(a, env) for a in e.args]
            return self.call_func(e.name, args)
        raise RuntimeError(f"Cannot evaluate {e}")


# ==========================================
# 6. C99 CODE GENERATOR
# ==========================================

C_TYPES = {
    "i64": "int64_t",
    "f64": "double",
    "bool": "bool",
    "str": "const char*",
    "Buffer": "DuckBuffer",
    "&Buffer": "const DuckBuffer*",
    "&mut Buffer": "DuckBuffer*",
    "Tensor": "DuckTensor",
    "&Tensor": "const DuckTensor*",
    "&mut Tensor": "DuckTensor*",
    "void": "void",
}

class CCodegen:
    def __init__(self, program: Program, checker: TypeSafetyChecker):
        self.program = program
        self.checker = checker
        self.var_types: Dict[str, str] = {}
        self.c_types: Dict[str, str] = dict(C_TYPES)
        for st in program.structs:
            self.c_types[st.name] = st.name
            self.c_types[f"&{st.name}"] = f"const {st.name}*"
            self.c_types[f"&mut {st.name}"] = f"{st.name}*"

    def _free_fn_for(self, rtype: str) -> str:
        if rtype == "Buffer":
            return "free_buf"
        if rtype == "Tensor":
            return "free_tensor"
        return f"free_{rtype}"

    def generate(self) -> str:
        lines = [
            "#include <stdio.h>",
            "#include <stdlib.h>",
            "#include <stdint.h>",
            "#include <stdbool.h>",
            "",
            "typedef struct { int64_t* ptr; int64_t len; } DuckBuffer;",
            "static DuckBuffer alloc_buf(int64_t len) {",
            "    int64_t* p = (int64_t*)calloc((size_t)len, sizeof(int64_t));",
            "    if (!p) { fprintf(stderr, \"Out of memory\\n\"); exit(1); }",
            "    return (DuckBuffer){ p, len };",
            "}",
            "static void free_buf(DuckBuffer* b) { if (b->ptr) { free(b->ptr); b->ptr = NULL; b->len = 0; } }",
            "static int64_t buf_len(const DuckBuffer* b) { return b->len; }",
            "static int64_t duck_get(const DuckBuffer* b, int64_t idx) {",
            "    if (idx < 0 || idx >= b->len) {",
            "        fprintf(stderr, \"[Duck Runtime Panic] Buffer index out of bounds: %lld (len=%lld)\\n\", (long long)idx, (long long)b->len);",
            "        exit(1);",
            "    }",
            "    return b->ptr[idx];",
            "}",
            "static void duck_set(DuckBuffer* b, int64_t idx, int64_t val) {",
            "    if (idx < 0 || idx >= b->len) {",
            "        fprintf(stderr, \"[Duck Runtime Panic] Buffer index out of bounds: %lld (len=%lld)\\n\", (long long)idx, (long long)b->len);",
            "        exit(1);",
            "    }",
            "    b->ptr[idx] = val;",
            "}",
            "typedef struct { double* ptr; int64_t rows; int64_t cols; } DuckTensor;",
            "static DuckTensor tensor(int64_t rows, int64_t cols) {",
            "    if (rows <= 0 || cols <= 0) { fprintf(stderr, \"[Duck Runtime Panic] Tensor dimensions must be positive\\n\"); exit(1); }",
            "    double* p = (double*)calloc((size_t)(rows * cols), sizeof(double));",
            "    if (!p) { fprintf(stderr, \"Out of memory\\n\"); exit(1); }",
            "    return (DuckTensor){ p, rows, cols };",
            "}",
            "static void free_tensor(DuckTensor* t) { if (t->ptr) { free(t->ptr); t->ptr = NULL; t->rows = 0; t->cols = 0; } }",
            "static int64_t t_rows(const DuckTensor* t) { return t->rows; }",
            "static int64_t t_cols(const DuckTensor* t) { return t->cols; }",
            "static double duck_tget(const DuckTensor* t, int64_t r, int64_t c) {",
            "    if (r < 0 || r >= t->rows || c < 0 || c >= t->cols) {",
            "        fprintf(stderr, \"[Duck Runtime Panic] Tensor index out of bounds: [%lld, %lld] for (%lldx%lld)\\n\", (long long)r, (long long)c, (long long)t->rows, (long long)t->cols);",
            "        exit(1);",
            "    }",
            "    return t->ptr[r * t->cols + c];",
            "}",
            "static void duck_tset(DuckTensor* t, int64_t r, int64_t c, double val) {",
            "    if (r < 0 || r >= t->rows || c < 0 || c >= t->cols) {",
            "        fprintf(stderr, \"[Duck Runtime Panic] Tensor index out of bounds: [%lld, %lld] for (%lldx%lld)\\n\", (long long)r, (long long)c, (long long)t->rows, (long long)t->cols);",
            "        exit(1);",
            "    }",
            "    t->ptr[r * t->cols + c] = val;",
            "}",
            "static double dot(const DuckTensor* a, const DuckTensor* b) {",
            "    int64_t n = a->rows * a->cols;",
            "    if (n != b->rows * b->cols) { fprintf(stderr, \"[Duck Runtime Panic] dot size mismatch\\n\"); exit(1); }",
            "    double acc = 0.0; for (int64_t i = 0; i < n; i++) acc += a->ptr[i] * b->ptr[i]; return acc;",
            "}",
            "static DuckTensor matmul(const DuckTensor* a, const DuckTensor* b) {",
            "    if (a->cols != b->rows) { fprintf(stderr, \"[Duck Runtime Panic] matmul shape mismatch\\n\"); exit(1); }",
            "    DuckTensor out = tensor(a->rows, b->cols);",
            "    for (int64_t i = 0; i < a->rows; i++)",
            "        for (int64_t k = 0; k < a->cols; k++) {",
            "            double aik = a->ptr[i * a->cols + k];",
            "            for (int64_t j = 0; j < b->cols; j++) out.ptr[i * b->cols + j] += aik * b->ptr[k * b->cols + j];",
            "        }",
            "    return out;",
            "}",
            "static DuckTensor relu(const DuckTensor* t) {",
            "    DuckTensor out = tensor(t->rows, t->cols);",
            "    int64_t n = t->rows * t->cols;",
            "    for (int64_t i = 0; i < n; i++) out.ptr[i] = t->ptr[i] > 0.0 ? t->ptr[i] : 0.0;",
            "    return out;",
            "}",
            "static DuckTensor add_bias(const DuckTensor* t, const DuckTensor* b) {",
            "    DuckTensor out = tensor(t->rows, t->cols);",
            "    if (b->rows == t->rows && b->cols == t->cols) {",
            "        int64_t n = t->rows * t->cols;",
            "        for (int64_t i = 0; i < n; i++) out.ptr[i] = t->ptr[i] + b->ptr[i];",
            "    } else if (b->rows == 1 && b->cols == t->cols) {",
            "        for (int64_t r = 0; r < t->rows; r++)",
            "            for (int64_t c = 0; c < t->cols; c++) out.ptr[r * t->cols + c] = t->ptr[r * t->cols + c] + b->ptr[c];",
            "    } else { fprintf(stderr, \"[Duck Runtime Panic] add_bias shape mismatch\\n\"); exit(1); }",
            "    return out;",
            "}",
            "static DuckTensor transpose(const DuckTensor* t) {",
            "    DuckTensor out = tensor(t->cols, t->rows);",
            "    for (int64_t r = 0; r < t->rows; r++)",
            "        for (int64_t c = 0; c < t->cols; c++) out.ptr[c * t->rows + r] = t->ptr[r * t->cols + c];",
            "    return out;",
            "}",
            "static DuckTensor sub(const DuckTensor* a, const DuckTensor* b) {",
            "    if (a->rows != b->rows || a->cols != b->cols) { fprintf(stderr, \"[Duck Runtime Panic] sub shape mismatch\\n\"); exit(1); }",
            "    DuckTensor out = tensor(a->rows, a->cols);",
            "    int64_t n = a->rows * a->cols;",
            "    for (int64_t i = 0; i < n; i++) out.ptr[i] = a->ptr[i] - b->ptr[i];",
            "    return out;",
            "}",
            "static DuckTensor scale(const DuckTensor* t, double s) {",
            "    DuckTensor out = tensor(t->rows, t->cols);",
            "    int64_t n = t->rows * t->cols;",
            "    for (int64_t i = 0; i < n; i++) out.ptr[i] = t->ptr[i] * s;",
            "    return out;",
            "}",
            "static DuckTensor mul_elem(const DuckTensor* a, const DuckTensor* b) {",
            "    if (a->rows != b->rows || a->cols != b->cols) { fprintf(stderr, \"[Duck Runtime Panic] mul_elem shape mismatch\\n\"); exit(1); }",
            "    DuckTensor out = tensor(a->rows, a->cols);",
            "    int64_t n = a->rows * a->cols;",
            "    for (int64_t i = 0; i < n; i++) out.ptr[i] = a->ptr[i] * b->ptr[i];",
            "    return out;",
            "}",
            "static DuckTensor relu_grad(const DuckTensor* t) {",
            "    DuckTensor out = tensor(t->rows, t->cols);",
            "    int64_t n = t->rows * t->cols;",
            "    for (int64_t i = 0; i < n; i++) out.ptr[i] = t->ptr[i] > 0.0 ? 1.0 : 0.0;",
            "    return out;",
            "}",
            "static double mse_loss(const DuckTensor* pred, const DuckTensor* target) {",
            "    if (pred->rows != target->rows || pred->cols != target->cols) { fprintf(stderr, \"[Duck Runtime Panic] mse_loss shape mismatch\\n\"); exit(1); }",
            "    int64_t n = pred->rows * pred->cols;",
            "    double acc = 0.0;",
            "    for (int64_t i = 0; i < n; i++) { double d = pred->ptr[i] - target->ptr[i]; acc += d * d; }",
            "    return acc / (double)n;",
            "}",
            "static void duck_print_tensor(const DuckTensor* t) {",
            "    printf(\"Tensor(%lldx%lld): [\", (long long)t->rows, (long long)t->cols);",
            "    for (int64_t r = 0; r < t->rows; r++) {",
            "        if (r > 0) printf(\", \");",
            "        printf(\"[\");",
            "        for (int64_t c = 0; c < t->cols; c++) {",
            "            if (c > 0) printf(\", \");",
            "            printf(\"%.4f\", t->ptr[r * t->cols + c]);",
            "        }",
            "        printf(\"]\");",
            "    }",
            "    printf(\"]\\n\");",
            "}",
            "",
        ]
        for st in self.program.structs:
            lines.append("typedef struct {")
            for fname, ftype in st.fields:
                lines.append(f"    {self.c_types[ftype]} {fname};")
            lines.append(f"}} {st.name};")
            if st.name in self.checker.owned_types:
                lines.append(f"static void free_{st.name}({st.name}* s) {{")
                for fname, ftype in st.fields:
                    if ftype in self.checker.owned_types:
                        lines.append(f"    {self._free_fn_for(ftype)}(&s->{fname});")
                lines.append("}")
            lines.append("")

        for f in self.program.functions:
            params_str = ", ".join(f"{self.c_types[t]} {n}" for n, t in f.params) or "void"
            ret_c = "int" if f.name == "main" else self.c_types[f.ret_type]
            lines.append(f"{ret_c} {f.name}({params_str});")
        lines.append("")

        for f in self.program.functions:
            self.var_types = {n: t for n, t in f.params}
            params_str = ", ".join(f"{self.c_types[t]} {n}" for n, t in f.params) or "void"
            ret_c = "int" if f.name == "main" else self.c_types[f.ret_type]
            lines.append(f"{ret_c} {f.name}({params_str}) {{")
            owned_resources: List[Tuple[str, str]] = [(n, t) for n, t in f.params if t in self.checker.owned_types]
            for s in f.body:
                self.emit_stmt(s, lines, indent=4, owned_resources=owned_resources)
            self._emit_cleanup(owned_resources, lines, "    ")
            if f.name == "main" and f.ret_type == "void":
                lines.append("    return 0;")
            lines.append("}")
            lines.append("")
        return "\n".join(lines)

    def infer_expr_type(self, expr: Expr) -> str:
        if isinstance(expr, Literal):
            return expr.lit_type
        if isinstance(expr, VarExpr):
            return self.var_types[expr.name]
        if isinstance(expr, BorrowExpr):
            base_t = self.infer_expr_type(expr.target)
            return f"&mut {base_t}" if expr.mutable else f"&{base_t}"
        if isinstance(expr, FieldExpr):
            target_t = self.infer_expr_type(expr.target)
            struct_name = self.checker._strip_ref(target_t)
            return self.checker.structs[struct_name][expr.field]
        if isinstance(expr, StructLitExpr):
            return expr.name
        if isinstance(expr, UnaryOp):
            return self.infer_expr_type(expr.operand)
        if isinstance(expr, IndexExpr):
            target_t = self.infer_expr_type(expr.target)
            return "f64" if "Tensor" in target_t else "i64"
        if isinstance(expr, BinOp):
            if expr.op in ("==", "!=", "<", ">", "<=", ">="):
                return "bool"
            return self.infer_expr_type(expr.left)
        if isinstance(expr, CallExpr):
            return self.checker.funcs[expr.name][1]
        return "i64"

    def _emit_cleanup(self, resources: List[Tuple[str, str]], lines: List[str], pad: str) -> None:
        for name, rtype in resources:
            lines.append(f"{pad}{self._free_fn_for(rtype)}(&{name});")

    def emit_stmt(self, s: Stmt, lines: List[str], indent: int, owned_resources: List[Tuple[str, str]]):
        pad = " " * indent
        if isinstance(s, LetStmt):
            self.var_types[s.name] = s.var_type
            c_t = self.c_types[s.var_type]
            lines.append(f"{pad}{c_t} {s.name} = {self.emit_expr(s.expr)};")
            if s.var_type in self.checker.owned_types:
                owned_resources.append((s.name, s.var_type))
                if isinstance(s.expr, VarExpr):
                    if s.var_type in ("Buffer", "Tensor"):
                        lines.append(f"{pad}{s.expr.name}.ptr = NULL; // moved")
                    else:
                        lines.append(f"{pad}{s.expr.name} = ({c_t}){{0}}; // moved")
                elif isinstance(s.expr, StructLitExpr):
                    for _, fexpr in s.expr.fields:
                        if isinstance(fexpr, VarExpr):
                            ft = self.var_types.get(fexpr.name, "")
                            if ft in ("Buffer", "Tensor"):
                                lines.append(f"{pad}{fexpr.name}.ptr = NULL; // moved into {s.name}")
                            elif ft in self.checker.owned_types:
                                lines.append(f"{pad}{fexpr.name} = ({self.c_types[ft]}){{0}}; // moved into {s.name}")
        elif isinstance(s, AssignStmt):
            lines.append(f"{pad}{s.name} = {self.emit_expr(s.expr)};")
        elif isinstance(s, FieldAssignStmt):
            obj_t = self.infer_expr_type(s.obj)
            op = "->" if obj_t.startswith("&") else "."
            lines.append(f"{pad}{self.emit_expr(s.obj)}{op}{s.field} = {self.emit_expr(s.expr)};")
        elif isinstance(s, IndexAssignStmt):
            target_t = self.infer_expr_type(s.target)
            target_c = self.emit_expr(s.target)
            ptr_c = f"&({target_c})" if target_t in ("Buffer", "Tensor") else target_c
            if "Tensor" in target_t:
                lines.append(f"{pad}duck_tset({ptr_c}, {self.emit_expr(s.indices[0])}, {self.emit_expr(s.indices[1])}, {self.emit_expr(s.expr)});")
            else:
                lines.append(f"{pad}duck_set({ptr_c}, {self.emit_expr(s.indices[0])}, {self.emit_expr(s.expr)});")
        elif isinstance(s, ReturnStmt):
            if s.expr is None:
                self._emit_cleanup(owned_resources, lines, pad)
                lines.append(f"{pad}return;")
            else:
                lines.append(f"{pad}return {self.emit_expr(s.expr)};")
        elif isinstance(s, PrintStmt):
            t = self.infer_expr_type(s.expr)
            val = self.emit_expr(s.expr)
            if t == "i64":
                lines.append(f'{pad}printf("%lld\\n", (long long)({val}));')
            elif t == "f64":
                lines.append(f'{pad}printf("%g\\n", {val});')
            elif t == "bool":
                lines.append(f'{pad}printf("%s\\n", ({val}) ? "true" : "false");')
            elif t == "str":
                lines.append(f'{pad}printf("%s\\n", {val});')
            elif t == "Buffer":
                lines.append(f'{pad}printf("Buffer(len=%lld)\\n", (long long)({val}).len);')
            elif t in ("&Buffer", "&mut Buffer"):
                lines.append(f'{pad}printf("Buffer(len=%lld)\\n", (long long)({val})->len);')
            elif t == "Tensor":
                lines.append(f"{pad}{{ DuckTensor _tmp_t = {val}; duck_print_tensor(&_tmp_t); }}")
            elif t in ("&Tensor", "&mut Tensor"):
                lines.append(f"{pad}duck_print_tensor({val});")
        elif isinstance(s, IfStmt):
            lines.append(f"{pad}if ({self.emit_expr(s.cond)}) {{")
            then_owned: List[Tuple[str, str]] = []
            for sub in s.then_body:
                self.emit_stmt(sub, lines, indent + 4, then_owned)
            self._emit_cleanup(then_owned, lines, pad + "    ")
            lines.append(f"{pad}}}")
            if s.else_body:
                lines.append(f"{pad}else {{")
                else_owned: List[Tuple[str, str]] = []
                for sub in s.else_body:
                    self.emit_stmt(sub, lines, indent + 4, else_owned)
                self._emit_cleanup(else_owned, lines, pad + "    ")
                lines.append(f"{pad}}}")
        elif isinstance(s, WhileStmt):
            lines.append(f"{pad}while ({self.emit_expr(s.cond)}) {{")
            loop_owned: List[Tuple[str, str]] = []
            for sub in s.body:
                self.emit_stmt(sub, lines, indent + 4, loop_owned)
            self._emit_cleanup(loop_owned, lines, pad + "    ")
            lines.append(f"{pad}}}")
        elif isinstance(s, ExprStmt):
            lines.append(f"{pad}{self.emit_expr(s.expr)};")

    def emit_expr(self, e: Expr) -> str:
        if isinstance(e, Literal):
            return e.value
        if isinstance(e, VarExpr):
            return e.name
        if isinstance(e, BorrowExpr):
            return f"&({self.emit_expr(e.target)})"
        if isinstance(e, FieldExpr):
            target_t = self.infer_expr_type(e.target)
            op = "->" if target_t.startswith("&") else "."
            return f"({self.emit_expr(e.target)}{op}{e.field})"
        if isinstance(e, StructLitExpr):
            fields_c = ", ".join(f".{fn} = {self.emit_expr(fe)}" for fn, fe in e.fields)
            return f"({e.name}){{ {fields_c} }}"
        if isinstance(e, UnaryOp):
            return f"({e.op}{self.emit_expr(e.operand)})"
        if isinstance(e, IndexExpr):
            target_t = self.infer_expr_type(e.target)
            target_c = self.emit_expr(e.target)
            ptr_c = f"&({target_c})" if target_t in ("Buffer", "Tensor") else target_c
            if "Tensor" in target_t:
                return f"duck_tget({ptr_c}, {self.emit_expr(e.indices[0])}, {self.emit_expr(e.indices[1])})"
            return f"duck_get({ptr_c}, {self.emit_expr(e.indices[0])})"
        if isinstance(e, BinOp):
            return f"({self.emit_expr(e.left)} {e.op} {self.emit_expr(e.right)})"
        if isinstance(e, CallExpr):
            args_str = ", ".join(self.emit_expr(a) for a in e.args)
            return f"{e.name}({args_str})"
        return ""


# ==========================================
# 7. COMPILER DRIVER
# ==========================================

def compile_duck(source_path: str, out_binary: Optional[str] = None, run_vm: bool = False) -> None:
    with open(source_path, "r", encoding="utf-8") as f:
        code = f.read()

    tokens = tokenize(code)
    program = Parser(tokens).parse_program()
    checker = TypeSafetyChecker(program)
    checker.check()

    if run_vm:
        print(f"[Duck Code] Safety checks passed! Running '{source_path}' on Duck VM...")
        DuckVM(program).run()
        return

    base = os.path.splitext(out_binary or source_path)[0]
    c_path = base + ".c"
    c_code = CCodegen(program, checker).generate()
    with open(c_path, "w", encoding="utf-8") as f:
        f.write(c_code)

    cc = shutil.which("gcc") or shutil.which("clang")
    if not cc:
        print(f"[Duck Code] Generated C99 code -> {c_path}")
        print("[Duck Code] No GCC/Clang found on PATH. Running on built-in Duck VM instead:\n")
        DuckVM(program).run()
        return

    out_path = out_binary or (base + (".exe" if os.name == "nt" else ""))
    res = subprocess.run([cc, "-O2", c_path, "-o", out_path], capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"{cc} compilation failed:\n{res.stderr}")
    print(f"[Duck Code] Compiled successfully -> {out_path} (via {c_path})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python duck_compiler.py run <source.duck>")
        print("  python duck_compiler.py build <source.duck> [output_binary]")
        print("  python duck_compiler.py <source.duck> --run")
        sys.exit(1)

    cmd = sys.argv[1]
    if cmd == "run":
        if len(sys.argv) < 3:
            print("Usage: python duck_compiler.py run <source.duck>", file=sys.stderr)
            sys.exit(1)
        src = sys.argv[2]
        run_mode = True
        out = None
    elif cmd == "build":
        if len(sys.argv) < 3:
            print("Usage: python duck_compiler.py build <source.duck> [output_binary]", file=sys.stderr)
            sys.exit(1)
        src = sys.argv[2]
        run_mode = False
        out = sys.argv[3] if len(sys.argv) > 3 else None
    else:
        src = cmd
        run_mode = "--run" in sys.argv[2:]
        out = next((a for a in sys.argv[2:] if not a.startswith("-")), None)
    try:
        compile_duck(src, out, run_vm=run_mode)
    except DuckRuntimePanic as e:
        print(f"[Duck Runtime Panic] {e}", file=sys.stderr)
        sys.exit(1)
    except (SyntaxError, SafetyError, RuntimeError) as e:
        print(f"[Duck Code Compile Error] {e}", file=sys.stderr)
        sys.exit(1)