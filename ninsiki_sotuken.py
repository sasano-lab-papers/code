# -*- coding: utf-8 -*-
"""
voice_decl_v3.py
Whisper(ローカル) + 発話文法(日本語) + (任意) cursor_position.json + Clang AST で “賢い挿入” をする V3。

依存:
  pip install openai-whisper sounddevice soundfile keyboard clang
  ※ smart-insert を使うなら LLVM(Clang) を入れて libclang パスを --clang-lib で指定

cursor_position.json 例:
  {"file":"D:/work/main.c","line":12,"column":5}
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass, asdict
import difflib
import json
import os
import queue
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf
import keyboard
import whisper

try:
    import clang  # type: ignore
    import clang.cindex  # type: ignore
    HAVE_CLANG = True
except Exception:
    HAVE_CLANG = False


# -----------------------
# AST / Errors
# -----------------------

class ParseError(Exception):
    pass


@dataclass(frozen=True)
class DeclAST:
    base_kind: str              # "builtin" | "struct" | "union" | "enum"
    base_name: str              # builtin: int/char/... それ以外: 型名
    modifiers: Tuple[str, ...] = ()
    ptr: int = 0
    arr_dims: Tuple[int, ...] = ()
    ident: str = "var"
    init: Optional[str] = None
    raw_name: Optional[str] = None
    candidates: Tuple[str, ...] = ()

    def c_type_string(self) -> str:
        if self.base_kind == "builtin":
            mods = list(self.modifiers)
            order = {"unsigned": 0, "signed": 0, "short": 1, "long": 1}
            mods.sort(key=lambda x: (order.get(x, 9), x))
            return (" ".join(mods + [self.base_name])).strip()
        return f"{self.base_kind} {self.base_name}".strip()

    def declarator_string(self, ident_override: Optional[str] = None) -> str:
        ident = ident_override or self.ident
        stars = "*" * max(self.ptr, 0)
        dims = "".join([f"[{d}]" for d in self.arr_dims])
        # NOTE: pointer-to-array のように括弧が必要な宣言は未対応（拡張点）
        return f"{stars}{ident}{dims}"

    def full_decl_string(self, ident_override: Optional[str] = None) -> str:
        ctype = self.c_type_string()
        decl = self.declarator_string(ident_override)
        if self.init is not None:
            return f"{ctype} {decl} = {self.init};"
        return f"{ctype} {decl};"


@dataclass
class ParseContext:
    last_type: Optional[DeclAST] = None
    strict_name: bool = True


@dataclass
class CursorInfo:
    file: str
    line: int
    column: int


# -----------------------
# Dictionaries / Normalization
# -----------------------

NAME_CANDIDATES: Dict[str, List[str]] = {
    "スコア": ["score", "score_val"],
    "カウント": ["count", "cnt"],
    "バッファ": ["buffer", "buf"],
    "バッハ": ["buffer", "buf"],
    "パフ": ["buffer", "buf"],
    "パッパ": ["buffer", "buf"],
    "フラグ": ["flag", "is_ok"],
    "ピー": ["p", "ptr"],
    "エー": ["a", "arrA"],
    "ビー": ["b", "buf"],
    "エネミー": ["enemy", "enemy_obj"],
    "プレイヤー": ["player", "pl"],
    "プレイヤーネーム": ["playername", "player_name", "name"],
    "プレイヤネーム": ["playername", "player_name", "name"],
    # 追加: 英単語（カタカナ化）を識別子へ救済
    "ベロシティ": ["velocity"],
    "べろしてぃ": ["velocity"],
    "ベロスティ": ["velocity"],
    "ベロスティー": ["velocity"],
    "グローバルテンプルジャー": ["globaltemperature", "globalTemperature"],
    "グローバルテンパレチャー": ["globaltemperature", "globalTemperature"],
    "グローバルテンプラチャ": ["globaltemperature", "globalTemperature"],
    # 追加: カタカナのアルファベット（単発）
    "エ": ["e", "E"],
    "ティ": ["t", "T"],
    "ピー": ["p", "ptr"],
}

# 型名(構造体/共用体/列挙体)の候補（日本語→英字）
TYPE_NAME_CANDIDATES: Dict[str, str] = {
    "プレイヤー": "Player",
    "ぷれいやー": "Player",
    "エネミー": "Enemy",
    "えねみー": "Enemy",
    "データ": "Data",
    "でーた": "Data",
    "モード": "Mode",
    "もーど": "Mode",
}


KW_PTR = {"ポインタ", "pointer"}
KW_ARR = {"配列", "array"}
KW_INIT = {"初期値", "init"}
KW_STRUCT = {"構造体", "struct"}
KW_UNION = {"共用体", "union"}
KW_ENUM = {"列挙体", "enum"}
KW_CANCEL = {"キャンセル", "cancel", "終了", "やめる"}

BASE_TYPE_MAP = {
    "int": "int", "イント": "int", "インと": "int", "インタ": "int", "いんた": "int",
    "char": "char", "キャラ": "char", "チャー": "char",
    "float": "float", "フロート": "float",
    "double": "double", "ダブル": "double",
    "void": "void", "ヴォイド": "void",
    "チェア": "char", "ちぇあ": "char",
    "シーエイチエイアール": "char", "しーえいちえいあーる": "char",
}

# v3patch: 互換名（旧版の参照: BUILTIN_MAP）
BUILTIN_MAP = BASE_TYPE_MAP

MOD_MAP = {
    "long": "long", "ロング": "long",
    "short": "short", "ショート": "short",
    "signed": "signed", "サインド": "signed",
    "unsigned": "unsigned", "アンサインド": "unsigned",
"アンセインド": "unsigned",
    "あんせいんど": "unsigned",
    "アンザインド": "unsigned",

}

TOKEN_NORMALIZE = {
    "ぽいんた": "ポインタ",
    "ポインター": "ポインタ",
    "はいれつ": "配列",
    "しょきち": "初期値",
    "こうぞうたい": "構造体",
    "きょうようたい": "共用体",
    "れっきょたい": "列挙体",
    "構造タイ": "構造体",
    "構造たい": "構造体",
    "構造対": "構造体",
    "構造台": "構造体",
    "構造大": "構造体",
    "構造隊": "構造体",
    "共用タイ": "共用体",
    "共用たい": "共用体",
    "列挙タイ": "列挙体",
    "列挙たい": "列挙体",
    "ポイント": "ポインタ",
    "ぽいんと": "ポインタ",
    "ぼいんた": "ポインタ",
    "ぼいんたー": "ポインタ",
    "ぽいんたー": "ポインタ",
# 追加: 誤認識救済
    "排列": "配列",
    "列気体": "列挙体",
    "アンセインド": "unsigned",
    "あんせいんど": "unsigned",
    "アンザインド": "unsigned",
    "ゼロ": "0",
    "れい": "0",
    # 追加: pointer が「プリンタ」等に化ける救済
    "プリンタ": "ポインタ",
    "プリンター": "ポインタ",
    "ぷりんた": "ポインタ",
    "ぷりんたー": "ポインタ",
    "printer": "ポインタ",

    # 追加: player が「ペイヤー」等に化ける救済
    "ペイヤー": "プレイヤー",
    "ぺいやー": "プレイヤー",
    "ペイヤ": "プレイヤ",
    "ぺいや": "プレイヤ",
    "ペイヤーネーム": "プレイヤーネーム",
    "ぺいやーねーむ": "プレイヤーネーム",
    "プレイヤネーム": "プレイヤーネーム",

    # 追加: buffer が「バッハ/パフ/パッパ」に化ける救済
    "バッハ": "バッファ",
    "パフ": "バッファ",
    "パッパ": "バッファ",


}

RE_SPACES = re.compile(r"\s+")
RE_PUNCT = re.compile(r"[，,、。．\.・･·•‐‑‒–—−―-]+")
RE_NUM = re.compile(r"^[0-9]+$")

# 数詞（音声誤認識）→数字
NUM_WORD_MAP = {
    "ゼロ": "0", "れい": "0", "零": "0",
    "いち": "1", "一": "1", "ワン": "1", "1": "1",
    "に": "2", "二": "2", "ツー": "2", "2": "2",
    "さん": "3", "三": "3", "スリー": "3", "3": "3",
    "よん": "4", "四": "4", "フォー": "4", "4": "4",
    "ご": "5", "五": "5", "ファイブ": "5", "5": "5",
    "ろく": "6", "六": "6", "シックス": "6", "6": "6",
    "なな": "7", "七": "7", "セブン": "7", "7": "7",
    "はち": "8", "八": "8", "エイト": "8", "8": "8",
    "きゅう": "9", "九": "9", "ナイン": "9", "9": "9",
    "じゅう": "10", "十": "10", "テン": "10", "10": "10",
}


# よく使う型名の別名（Whisperの日本語表記→Cの型名）
TYPE_ALIAS_MAP = {
    "プレイヤー": "Player",
    "プレイヤ": "Player",
    "ぷれいやー": "Player",
    "モード": "Mode",
    "もーど": "Mode",
    "データ": "Data",
    "でーた": "Data",
    "エネミー": "Enemy",
    "えねみー": "Enemy",

}

# 正規化: Whisperの出力は「イント配列10A」のようにスペースが消えることがあるので、
# 既知キーワードの周囲・数字境界にスペースを挿入してトークン化しやすくする。
KEYWORDS_FOR_SPLIT = sorted(
    set(
        list(BUILTIN_MAP.keys())
        + list(MOD_MAP.keys())
        + list(TOKEN_NORMALIZE.keys())
        + list(KW_PTR)
        + list(KW_ARR)
        + list(KW_INIT)
        + list(KW_STRUCT)
        + list(KW_UNION)
        + list(KW_ENUM)
    ),
    key=len,
    reverse=True,
)

# キーワードにスペースを挿入（大小文字は無視）
RE_KW_SPLIT = re.compile(
    "(" + "|".join(map(re.escape, KEYWORDS_FOR_SPLIT)) + ")",
    flags=re.IGNORECASE,
)

# 数字と文字（英字/日本語）の境界にスペースを入れる: 10A / 配列10 / int10 など
RE_BOUNDARY_ND = re.compile(r"([A-Za-zぁ-んァ-ン一-龥])([0-9])")
RE_BOUNDARY_DN = re.compile(r"([0-9])([A-Za-zぁ-んァ-ン一-龥])")

# 日本語と英字の境界にスペースを入れる: プレイヤーP / Pプレイヤー など
RE_BOUNDARY_JA = re.compile(r"([ぁ-んァ-ン一-龥])([A-Za-z])")
RE_BOUNDARY_AJ = re.compile(r"([A-Za-z])([ぁ-んァ-ン一-龥])")



STOPWORDS = {
    "じゃあ", "えっと", "あの", "その", "えー", "ええ", "んー", "うーん", "まあ", "まぁ", "それじゃ", "では"
}


def normalize_text(raw: str) -> str:
    s = raw.strip()

    # 特例: "int.ptr" のように '*' が '.' として認識されるケースをポインタ指定として解釈
    # 例: int.ptr -> int ポインタ ptr
    s = re.sub(r"\b(int|char|float|double|void)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\b", r"\1 ポインタ \2", s, flags=re.IGNORECASE)

    # 先頭フィラー除去（くっついていても除去）
    s = re.sub(r"^(じゃあ|えっと|あの|その|えー|ええ|んー|うーん|まあ|まぁ|それじゃ|では)+", "", s).strip()
    s = RE_PUNCT.sub(" ", s)
    s = s.replace("　", " ")

    # Whisperが「構造タイ」「共用タイ」などを返すことがあるので先に置換（連結にも効かせる）
    s = s.replace("構造タイ", "構造体").replace("構造たい", "構造体")
    s = s.replace("構造対", "構造体")
    s = s.replace("構造台", "構造体")
    s = s.replace("構造大", "構造体")
    s = s.replace("構造隊", "構造体")
    s = s.replace("共用タイ", "共用体").replace("共用たい", "共用体")
    s = s.replace("列挙タイ", "列挙体").replace("列挙たい", "列挙体")

    # 長音が分離するケース（エネミ ー / プレイヤ ー など）を修復
    s = re.sub(r"エネミ\s+ー", "エネミー", s)
    s = re.sub(r"プレイヤ\s+ー", "プレイヤー", s)


    # 「ポイント」が「ポ イント」→「ポ int」になる事故を防ぐため、先にポインタへ寄せる
    s = s.replace("ポイント", "ポインタ")
    s = s.replace("ぽいんと", "ポインタ")
    s = s.replace("ぼいんた", "ポインタ")

    # 「イント配列10A」「構造体プレイヤーP」のような連結を崩す
    s = RE_KW_SPLIT.sub(r" \1 ", s)
    s = RE_BOUNDARY_ND.sub(r"\1 \2", s)
    s = RE_BOUNDARY_DN.sub(r"\1 \2", s)
    s = RE_BOUNDARY_JA.sub(r"\1 \2", s)
    s = RE_BOUNDARY_AJ.sub(r"\1 \2", s)

    s = RE_SPACES.sub(" ", s).strip()

    toks: List[str] = []
    for t in s.split():
        # かな/誤字の正規化（日本語）
        t = TOKEN_NORMALIZE.get(t, t)

        # 数詞→数字（初期値など）
        if t in NUM_WORD_MAP:
            t = NUM_WORD_MAP[t]

        # フィラー（じゃあ/えっと等）を落とす
        if t in STOPWORDS:
            continue

        # ASCIIは小文字化してマップに通す（Int/INT なども吸収）
        t_low = t.lower() if t.isascii() else t

        if t in BUILTIN_MAP:
            toks.append(BUILTIN_MAP[t])
            continue
        if t_low in BUILTIN_MAP:
            toks.append(BUILTIN_MAP[t_low])
            continue
        if t in MOD_MAP:
            toks.append(MOD_MAP[t])
            continue
        if t_low in MOD_MAP:
            toks.append(MOD_MAP[t_low])
            continue

        # 型名の別名（日本語→Cの型名）
        if t in TYPE_ALIAS_MAP:
            toks.append(TYPE_ALIAS_MAP[t])
            continue

        toks.append(t)


    # 補完: Whisperが「配列」を落として「int 6 QA」等になることがある。
    # 型指定の直後に数が続き、文中に '配列' が存在しない場合は、配列指定が省略されたとみなして補う。
    if "配列" not in toks and "array" not in toks and toks:
        # 型指定部の終端を推定（modifier* + (builtin|struct/union/enum typename)）
        i = 0
        while i < len(toks) and toks[i] in MOD_MAP:
            i += 1
        if i < len(toks):
            if toks[i] in ("struct", "union", "enum"):
                i += 2 if i + 1 < len(toks) else 1
            elif toks[i] in set(BUILTIN_MAP.values()):
                i += 1

        def _looks_num(t: str) -> bool:
            if not t:
                return False
            if RE_NUM.match(t):
                return True
            if t in KANJI_DIGITS or t == "十":
                return True
            # 例: Q -> 9
            if t in CONFUSABLE_DIGITS:
                return True
            return False

        if i < len(toks) and _looks_num(toks[i]):
            toks.insert(i, "配列")

    return " ".join(toks)

def paste_to_active_window(
    text: str,
    press_enter: bool = False,
) -> str:
    """
    生成した宣言文をクリップボードへコピーし、ユーザの「左クリック」をトリガに Ctrl+V で貼り付ける。

    方式（本研究の実験用）:
    - 候補選択 → VSCodeへ戻って貼り付けたい位置を左クリック → その瞬間に貼り付け（Ctrl+V）
    ※ delay やホットキー方式は使用しない。
    """
    try:
        import pyperclip  # pip install pyperclip
    except Exception:
        return "[ERROR] pyperclip が必要です: pip install pyperclip"

    try:
        from pynput.mouse import Listener, Button  # pip install pynput
    except Exception:
        return "[ERROR] 貼り付けのクリック待ちには pynput が必要です: pip install pynput"

    decl = text.rstrip() + "\n"
    try:
        pyperclip.copy(decl)
    except Exception as e:
        return f"[ERROR] クリップボードコピー失敗: {e}"

    print("[PASTE] VSCodeへ戻って貼り付けたい位置を左クリックしてください（クリックした瞬間に貼り付けます）…")

    def _on_click(x, y, button, pressed):
        if pressed and button == Button.left:
            return False  # Listener停止

    try:
        with Listener(on_click=_on_click) as listener:
            listener.join()
        keyboard.press_and_release("ctrl+v")
        if press_enter:
            keyboard.press_and_release("enter")
    except Exception as e:
        return f"[ERROR] 貼り付け操作失敗: {e}"

    return "[OK] VSCodeへ貼り付けました（Ctrl+V）"





def expand_norm_variants(raw_text: str, norm_text: str) -> List[str]:
    """Whisperが数を連結してしまった場合の救済。

    例: 「配列 2 3 a」と発話したのに「配列23a」と認識されるケース。
    raw_text に '配列23a' のような痕跡があるとき、正規化済みテキストに対して
    '配列 2 3 a' の候補も追加して解析を試す。
    """
    variants: List[str] = [norm_text]

    # 「配列23a」「array23A」など（2桁+英字が連結）
    for m in re.finditer(r"(?:配列|array)\s*(\d{2})(?=[A-Za-zＡ-Ｚａ-ｚ])", raw_text):
        num = m.group(1)
        # 10 -> 1 0 みたいな分割はノイズになりやすいので除外
        if "0" in num:
            continue
        d1, d2 = num[0], num[1]
        pat = rf"(?:配列|array)\s+{re.escape(num)}\s+"
        split = re.sub(pat, f"配列 {d1} {d2} ", norm_text, count=1)
        if split != norm_text and split not in variants:
            variants.insert(0, split)

    return variants


def fuzzy_fix_keyword(token: str, vocab: List[str], cutoff: float = 0.86) -> str:
    if token in vocab or len(token) > 8:
        return token
    cand = difflib.get_close_matches(token, vocab, n=1, cutoff=cutoff)
    return cand[0] if cand else token


def tokenize(text: str) -> List[str]:
    vocab = list(set(
        list(KW_PTR | KW_ARR | KW_INIT | KW_STRUCT | KW_UNION | KW_ENUM | KW_CANCEL)
        + list(BASE_TYPE_MAP.keys()) + list(MOD_MAP.keys())
    ))
    return [fuzzy_fix_keyword(t, vocab) for t in text.split()]


def sanitize_ident(raw: str) -> Tuple[str, Tuple[str, ...]]:
    cands = NAME_CANDIDATES.get(raw, [])
    if cands:
        return cands[0], tuple(cands)

    # Whisper が「A」のような英字1文字を返すことがある。
    # 研究用途では a/A の両候補を提示し、既定は小文字に寄せる。
    if len(raw) == 1 and raw.isascii() and raw.isalpha():
        lo = raw.lower()
        up = raw.upper()
        uniq: List[str] = []
        for x in (lo, up):
            if x not in uniq:
                uniq.append(x)
        return uniq[0], tuple(uniq)

    # ASCII英字が全て大文字のときは小文字も候補に含める（例: PTR -> ptr / PTR）
    if len(raw) >= 2 and raw.isascii() and raw.isalpha() and raw.upper() == raw:
        lo = raw.lower()
        up = raw.upper()
        uniq: List[str] = []
        for x in (lo, up):
            if x not in uniq:
                uniq.append(x)
        return uniq[0], tuple(uniq)

    safe = re.sub(r"[^0-9a-zA-Z_]", "", raw)
    if not safe:
        safe = "var"
    if re.match(r"^[0-9]", safe):
        safe = "v_" + safe

    # sanitize 後が英字1文字だけになった場合も a/A を提示（例: 「Ａ」→「A」）
    if len(safe) == 1 and safe.isascii() and safe.isalpha():
        lo = safe.lower()
        up = safe.upper()
        uniq: List[str] = []
        for x in (lo, up):
            if x not in uniq:
                uniq.append(x)
        return uniq[0], tuple(uniq)

    return safe, (safe,)
def sanitize_type_name(raw: str) -> str:
    # 日本語の型名（例: エネミー / プレイヤー）を英字へ救済
    raw = raw.strip()
    if raw in TYPE_NAME_CANDIDATES:
        return TYPE_NAME_CANDIDATES[raw]

    # 句読点などが混ざるケース（例: player.p）を軽く掃除
    raw2 = re.sub(r"[\./:。．、,・･·•]", " ", raw).strip()
    if raw2 in TYPE_NAME_CANDIDATES:
        return TYPE_NAME_CANDIDATES[raw2]

    # C識別子として使える文字だけ残す
    s = re.sub(r"[^0-9a-zA-Z_]", "", raw)
    if not s:
        # 最後の砦: どうしても英字にならない場合は固定名に逃がす
        # (※標準Cでは日本語識別子は非推奨のため)
        raise ParseError("型名が不正です。")
    if re.match(r"^[0-9]", s):
        s = "_" + s
    return s


def validate_builtin_combo(base: str, modifiers: List[str]) -> None:
    long_cnt = sum(1 for m in modifiers if m == "long")
    short_cnt = sum(1 for m in modifiers if m == "short")
    if long_cnt > 2:
        raise ParseError("long は最大2回（long long）まで。")
    if short_cnt > 1:
        raise ParseError("short は1回まで。")
    if long_cnt and short_cnt:
        raise ParseError("long と short は同時に不可。")
    if base == "double" and short_cnt:
        raise ParseError("short double は不可（long double は可）。")
    if base == "float" and long_cnt:
        raise ParseError("long float は不可（double/long double 推奨）。")
    if base not in {"int", "char", "double", "float"} and modifiers:
        raise ParseError(f"{base} に long/short/signed/unsigned は付けられません。")


KANJI_DIGITS = {"零":0,"〇":0,"一":1,"二":2,"三":3,"四":4,"五":5,"六":6,"七":7,"八":8,"九":9}

CONFUSABLE_DIGITS = {
    "O": 0, "o": 0,
    "I": 1, "l": 1, "L": 1, "i": 1,
    "Z": 2, "z": 2,
    "S": 5, "s": 5,
    "G": 6, "g": 6,
    "T": 7, "t": 7,
    "B": 8, "b": 8,
    "Q": 9, "q": 9,
}


def parse_int_token(tok: Optional[str]) -> Optional[int]:
    if tok is None:
        return None
    # Whisperの誤認識対策: 数字が英字に化けるケース（例: 9→Q）を数値として解釈
    if tok in CONFUSABLE_DIGITS:
        return CONFUSABLE_DIGITS[tok]
    if RE_NUM.match(tok):
        try:
            return int(tok)
        except Exception:
            return None
    if tok in KANJI_DIGITS:
        return KANJI_DIGITS[tok]
    if tok == "十":
        return 10
    m = re.fullmatch(r"([一二三四五六七八九])?十([一二三四五六七八九])?", tok)
    if m:
        tens = KANJI_DIGITS[m.group(1)] if m.group(1) else 1
        ones = KANJI_DIGITS[m.group(2)] if m.group(2) else 0
        return tens * 10 + ones
    return None


# -----------------------
# Parser (V3)
# -----------------------

def parse_utterance_v3(text: str, ctx: ParseContext) -> List[DeclAST]:
    toks = tokenize(text)
    if not toks:
        raise ParseError("入力が空です。")
    if any(t in KW_CANCEL for t in toks):
        raise ParseError("cancel")

    cands: List[DeclAST] = []
    errs: List[str] = []

    for allow in (False, True):
        try:
            cands.append(_parse_tokens(toks, ctx, allow_type_completion=allow))
        except Exception as e:
            errs.append(str(e))

    # 型が先頭に無さそうなときの救済（最後の型を先頭に補う）
    if ctx.last_type and toks and toks[0] not in BASE_TYPE_MAP and toks[0] not in KW_STRUCT|KW_UNION|KW_ENUM and toks[0] not in MOD_MAP:
        try:
            pseudo = [ctx.last_type.c_type_string()] + toks
            cands.append(_parse_tokens(pseudo, ctx, allow_type_completion=True))
        except Exception:
            pass

    if not cands:
        raise ParseError(" / ".join([e for e in errs if e]))

    uniq: List[DeclAST] = []
    seen = set()
    for a in cands:
        if a not in seen:
            uniq.append(a); seen.add(a)
    return uniq


def _parse_tokens(toks: List[str], ctx: ParseContext, allow_type_completion: bool) -> DeclAST:
    i = 0
    n = len(toks)
    base_kind: Optional[str] = None
    base_name: Optional[str] = None
    modifiers: List[str] = []
    ptr = 0
    arr_dims: List[int] = []
    init: Optional[str] = None

    def peek(j: int) -> Optional[str]:
        return toks[j] if 0 <= j < n else None

    # 型の決定（先頭付近）
    while i < n:
        t = toks[i]
        if t in MOD_MAP:
            modifiers.append(MOD_MAP[t]); i += 1; continue
        if t in KW_STRUCT:
            base_kind = "struct"; base_name = sanitize_type_name(peek(i+1) or ""); i += 2; break
        if t in KW_UNION:
            base_kind = "union"; base_name = sanitize_type_name(peek(i+1) or ""); i += 2; break
        if t in KW_ENUM:
            base_kind = "enum"; base_name = sanitize_type_name(peek(i+1) or ""); i += 2; break
        if t in BASE_TYPE_MAP:
            base_kind = "builtin"; base_name = BASE_TYPE_MAP[t]; i += 1; break
        break

    if base_kind is None or base_name is None:
        if allow_type_completion and ctx.last_type:
            base_kind = ctx.last_type.base_kind
            base_name = ctx.last_type.base_name
            modifiers = list(ctx.last_type.modifiers)
        else:
            # 型省略救済: 先頭がポインタ/配列/初期値なら int とみなす
            if toks and toks[0] in (KW_PTR | KW_ARR | KW_INIT):
                base_kind = "builtin"
                base_name = "int"
                modifiers = []
                i = 0
            else:
                raise ParseError("型が見つかりません（例: int / long int / struct Player）。")

    if base_kind == "builtin":
        validate_builtin_combo(base_name, modifiers)

    rest = toks[i:]

    # 初期値: 「初期値」の後ろを取り出す（途中で配列/ポインタが来たら打ち切る）
    if any(t in KW_INIT for t in rest):
        idx = next(j for j,t in enumerate(rest) if t in KW_INIT)
        if idx + 1 >= len(rest):
            raise ParseError("初期値の後に値が必要です。")
        init_tokens = rest[idx+1:]
        cut = len(init_tokens)
        for k,t in enumerate(init_tokens):
            if t in KW_PTR or t in KW_ARR or t in KW_INIT:
                cut = k; break
        init = " ".join(init_tokens[:cut]).strip()
        rest = rest[:idx] + init_tokens[cut:]

    cleaned: List[str] = []
    j = 0
    while j < len(rest):
        t = rest[j]

        # ポインタ: 「ポインタ」(1段) または「ポインタ 2」(段数指定) を許可
        if t in KW_PTR:
            n = parse_int_token(rest[j+1] if j+1 < len(rest) else None)
            if n is not None:
                ptr += n
                j += 2
            else:
                ptr += 1
                j += 1
            continue

        # 配列: 「配列 10」(1次元) / 「配列 2 3」(連続数で多次元) / 「配列 2 配列 3」もOK
        if t in KW_ARR:
            if j + 1 >= len(rest):
                raise ParseError("配列の後に長さ(数)が必要です（例: 配列 10）。")

            j += 1
            consumed = 0
            while j < len(rest):
                tok = rest[j]
                # 例: 「配列6QA」→ 正規化で「配列 6 QA」になることがある。
                # 配列次元として 'Q' を 9 と解釈できるように 'QA' を ['Q','A'] に分割する。
                if re.fullmatch(r"[A-Za-z]{2}", tok) and tok[0] in CONFUSABLE_DIGITS:
                    rest = rest[:j] + [tok[0], tok[1]] + rest[j+1:]
                    tok = rest[j]
                dim = parse_int_token(tok)
                if dim is None:
                    break
                arr_dims.append(dim)
                consumed += 1
                j += 1

            if consumed == 0:
                raise ParseError("配列の後に長さ(数)が必要です（例: 配列 10）。")
            continue

        if t in MOD_MAP and base_kind == "builtin":
            modifiers.append(MOD_MAP[t])
            j += 1
            continue

        cleaned.append(t)
        j += 1

    if ctx.strict_name:
        if len(cleaned) == 0:
            raise ParseError("変数名トークンが見つかりません。")
        # strict でも、認識が分割されやすい英単語/カタカナは結合して 1 変数名として扱う
        # （例: ベロス ティ / グローバル テンプル ジャー）
        # それでも明らかに不自然な場合は上位で候補選択に委ねる
    # 変数名が複数トークンに分割された場合は結合して救済（例: ベロス ティ -> ベロスティ）
    raw_name = ("".join(cleaned) if len(cleaned) >= 2 else (cleaned[-1] if cleaned else None))
    ident, cands = sanitize_ident(raw_name or "var")

    return DeclAST(
        base_kind=base_kind,
        base_name=base_name,
        modifiers=tuple(modifiers),
        ptr=ptr,
        arr_dims=tuple(arr_dims),
        ident=ident,
        init=init,
        raw_name=raw_name,
        candidates=tuple(cands),
    )


# -----------------------
# Audio + Whisper
# -----------------------

def choose_input_device() -> Optional[int]:
    try:
        devices = sd.query_devices()
    except Exception as e:
        print("[ERROR] デバイス取得失敗:", e)
        return None
    inputs = [i for i,d in enumerate(devices) if d.get("max_input_channels",0) > 0]
    if not inputs:
        print("[ERROR] 入力デバイスが見つかりません。")
        return None
    idx = inputs[0]
    print(f"[INFO] 入力デバイス: #{idx} {devices[idx]['name']}")
    return idx


def record_with_space(samplerate=16000, channels=1, out_dir="recordings", device: Optional[int]=None) -> Optional[Tuple[str, float]]:
    os.makedirs(out_dir, exist_ok=True)
    print("\n[READY] space長押しで録音 / 離して終了（qで終了）")
    while True:
        if keyboard.is_pressed("q"):
            return None
        if keyboard.is_pressed("space"):
            t_start = time.time()
            break
        time.sleep(0.01)

    q: "queue.Queue[np.ndarray]" = queue.Queue()
    frames: List[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        q.put(indata.copy())

    print("[REC] 録音中...")
    try:
        with sd.InputStream(samplerate=samplerate, channels=channels, callback=callback, device=device):
            while keyboard.is_pressed("space"):
                try:
                    frames.append(q.get(timeout=0.1))
                except queue.Empty:
                    pass
    except Exception as e:
        print("[ERROR] 録音失敗:", e)
        return None

    print("[REC] 終了")
    if not frames:
        print("[WARN] 録音データなし")
        return None

    audio = np.concatenate(frames, axis=0)
    path = os.path.join(out_dir, f"rec_{time.strftime('%Y%m%d_%H%M%S')}.wav")
    sf.write(path, audio, samplerate)
    print("[INFO] 保存:", path)
    return (path, t_start)


def transcribe_ja(model: "whisper.Whisper", wav: str) -> str:
    print("[INFO] 認識中:", wav)
    res = model.transcribe(wav, language="ja", task="transcribe")
    raw = (res.get("text") or "").strip()
    print("[INFO] 認識(生):", raw)
    norm = normalize_text(raw)
    print("[INFO] 認識(正規化):", norm)
    return raw


# -----------------------
# Smart insert (Clang)
# -----------------------

def load_cursor_json(path: str) -> CursorInfo:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return CursorInfo(file=d["file"], line=int(d["line"]), column=int(d.get("column",1)))


def configure_libclang(clang_lib_path: Optional[str]) -> None:
    if HAVE_CLANG and clang_lib_path:
        clang.cindex.Config.set_library_path(clang_lib_path)  # type: ignore


def normalize_type_for_match(type_spelling: str) -> str:
    s = re.sub(r"\b(const|volatile|restrict)\b", "", type_spelling)
    s = re.sub(r"[\*\[\]\(\)]", "", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s.replace(" ", "")


def infer_indent(lines: List[str], start_index: int, fallback="    ") -> str:
    for k in range(start_index, min(len(lines), start_index+50)):
        if lines[k].strip():
            return re.match(r"\s*", lines[k]).group(0)  # type: ignore
    return fallback


def append_declarator_to_line(original_line: str, declarator: str) -> str:
    line = original_line.rstrip("\n")
    m = re.search(r"(//.*|/\*.*?\*/)", line)
    code = line[:m.start()].rstrip() if m else line.rstrip()
    comment = line[m.start():] if m else ""
    semi = code.rfind(";")
    if semi != -1:
        before = code[:semi].rstrip()
        after = code[semi:]
        new_code = f"{before}, {declarator}{after}"
    else:
        new_code = f"{code}, {declarator};"
    return (f"{new_code} {comment}\n" if comment else f"{new_code}\n")


def find_enclosing_function(tu, file_path: str, line: int, col: int):
    CK = clang.cindex.CursorKind  # type: ignore

    def in_file(cur) -> bool:
        return cur.location.file is not None and os.path.normpath(cur.location.file.name) == os.path.normpath(file_path)

    def contains(cur) -> bool:
        if not in_file(cur):
            return False
        s, e = cur.extent.start, cur.extent.end
        if s.line < line < e.line:
            return True
        if s.line == line and s.column <= col:
            return True
        if e.line == line and col <= e.column:
            return True
        return False

    def walk(cur):
        if cur.kind == CK.FUNCTION_DECL and in_file(cur) and contains(cur):
            return cur
        for ch in cur.get_children():
            got = walk(ch)
            if got is not None:
                return got
        return None

    return walk(tu.cursor)


def collect_leading_decl_stmts(func_cursor):
    CK = clang.cindex.CursorKind  # type: ignore
    compound = None
    for ch in func_cursor.get_children():
        if ch.kind == CK.COMPOUND_STMT:
            compound = ch
            break
    if compound is None:
        return None, []
    decls = []
    for stmt in compound.get_children():
        if stmt.kind == CK.DECL_STMT:
            decls.append(stmt)
        else:
            break
    return compound, decls


def find_matching_decl_line(leading_decl_stmts, target_norm: str) -> Optional[int]:
    CK = clang.cindex.CursorKind  # type: ignore
    for stmt in leading_decl_stmts:
        for var in stmt.get_children():
            if var.kind == CK.VAR_DECL:
                if normalize_type_for_match((var.type.spelling or "").strip()) == target_norm:
                    return int(var.extent.start.line)
    return None


def smart_insert_into_source(
    cursor: CursorInfo,
    ast: DeclAST,
    chosen_ident: str,
    clang_lib_path: Optional[str],
    clang_args: Optional[List[str]],
    inplace: bool,
    backup: bool,
    emit_insertion_txt: Optional[str],
) -> str:
    if not HAVE_CLANG:
        raise RuntimeError("clang bindings がありません（pip install clang）。")
    if not os.path.exists(cursor.file):
        raise FileNotFoundError(f"cursor JSON の file が存在しません: {cursor.file}")

    configure_libclang(clang_lib_path)

    index = clang.cindex.Index.create()  # type: ignore
    args = clang_args or ["-std=c11"]
    tu = index.parse(cursor.file, args=args)  # type: ignore

    target_type = ast.c_type_string()
    target_norm = normalize_type_for_match(target_type)
    declarator = ast.declarator_string(ident_override=chosen_ident)
    full_decl = ast.full_decl_string(ident_override=chosen_ident)

    func = find_enclosing_function(tu, cursor.file, cursor.line, cursor.column)

    with open(cursor.file, "r", encoding="utf-8") as f:
        orig_lines = f.readlines()
    lines = list(orig_lines)

    if func is not None:
        compound, leading = collect_leading_decl_stmts(func)
        match_line = find_matching_decl_line(leading, target_norm)
        if match_line is not None:
            idx = match_line - 1
            lines[idx] = append_declarator_to_line(lines[idx], declarator)
            patch_line = match_line
            patch_text = lines[idx].rstrip("\n")
            msg = f"[OK] 関数 {func.spelling}: 既存宣言(line {match_line})へ追記"
        else:
            if leading:
                insert_after = int(leading[-1].extent.end.line)
            elif compound is not None:
                insert_after = int(compound.extent.start.line)  # '{' 行
            else:
                insert_after = cursor.line
            insert_index = min(max(insert_after, 0), len(lines))
            indent = infer_indent(lines, insert_index, fallback="    ")
            ins = indent + full_decl + "\n"
            lines.insert(insert_index, ins)
            patch_line = insert_after + 1
            patch_text = ins.rstrip("\n")
            msg = f"[OK] 関数 {func.spelling}: 新規宣言を line {patch_line} に挿入"
    else:
        insert_index = max(min(cursor.line - 1, len(lines)), 0)
        indent = infer_indent(lines, insert_index, fallback="")
        ins = indent + full_decl + "\n"
        lines.insert(insert_index, ins)
        patch_line = cursor.line
        patch_text = ins.rstrip("\n")
        msg = f"[OK] 関数外: line {patch_line} に挿入"

    if emit_insertion_txt:
        with open(emit_insertion_txt, "w", encoding="utf-8") as f:
            f.write(f"{patch_line}\n\t{patch_text}\n")

    if inplace:
        if backup:
            with open(cursor.file + ".bak", "w", encoding="utf-8") as bf:
                bf.writelines(orig_lines)
        with open(cursor.file, "w", encoding="utf-8") as f:
            f.writelines(lines)

    return msg


# -----------------------
# Main
# -----------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="small")
    ap.add_argument("--text", help="デバッグ: 認識テキストを直接指定")
    ap.add_argument("--paste-enter", action="store_true", help="貼り付け後にEnterで改行する")
    ap.add_argument("--lenient", action="store_true", help="余計なトークンが混ざっても最後の語を変数名として許容する")
    ap.add_argument("--smart-insert", action="store_true")
    ap.add_argument("--cursor-json", default="cursor_position.json")
    ap.add_argument("--clang-lib", default=None, help=r"例: C:\Program Files\LLVM\bin")
    ap.add_argument("--clang-arg", action="append", default=[], help="例: -Iinclude")
    ap.add_argument("--no-inplace", action="store_true")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--emit-insertion-txt", default=None)
    args = ap.parse_args()

    ctx = ParseContext(strict_name=False)  # 実験の安定性を優先して既定は寛容モード

    def handle(recognized: str, t_start: Optional[float] = None):
        print("\nWhisper認識(生):", recognized)
        norm = normalize_text(recognized)
        print("発話(正規化):", norm)

        variants = expand_norm_variants(recognized, norm)
        if len(variants) > 1:
            print("[INFO] 正規化補正: 多次元配列候補として再解釈 ->", " | ".join(variants))

        all_asts: List[DeclAST] = []
        errs: List[str] = []
        for v in variants:
            try:
                all_asts.extend(parse_utterance_v3(v, ctx))
            except ParseError as e:
                if str(e) == "cancel":
                    raise SystemExit(0)
                errs.append(str(e))

        if not all_asts:
            print("[ERROR] 解析失敗:", " / ".join([e for e in errs if e]))
            return

        # 変換候補の重複除去（順序維持）
        ast_list = []
        seen = set()
        for a in all_asts:
            if a in seen:
                continue
            ast_list.append(a)
            seen.add(a)

        print("\n--- AST候補 ---")
        for i,a in enumerate(ast_list, 1):
            print(f"[{i}] {asdict(a)}")

        print("\n--- C候補 ---")
        choices: List[Tuple[DeclAST,str]] = []
        k = 1
        for a in ast_list:
            names = list(a.candidates) if a.candidates else [a.ident]
            seen = set()
            for nm in names:
                if nm in seen:
                    continue
                seen.add(nm)
                print(f"[{k}] {a.full_decl_string(ident_override=nm)}")
                choices.append((a,nm))
                k += 1

        sel = input("適用する番号（Enter=1）: ").strip()
        idx = 0
        if sel:
            try:
                idx = max(0, min(int(sel)-1, len(choices)-1))
            except Exception:
                idx = 0
        ast, name = choices[idx]
        print("[SELECTED]", ast.full_decl_string(ident_override=name))
        # 実験用: 候補選択後は「クリック→貼り付け」のみを用いる
        msg = paste_to_active_window(
            ast.full_decl_string(ident_override=name),
            press_enter=args.paste_enter,
        )
        print(msg)
        # 計測は「貼り付け成功」時のみ確定
        if t_start is not None and msg.startswith("[OK]"):
            t_end = time.time()
            print(f"[TIME] space押下→貼り付け直後: {t_end - t_start:.3f}s")
        ctx.last_type = dataclasses.replace(ast, ident="var", raw_name=None, candidates=())

        if args.smart_insert:
            cur = load_cursor_json(args.cursor_json)
            msg = smart_insert_into_source(
                cur, ast, name,
                clang_lib_path=args.clang_lib,
                clang_args=args.clang_arg if args.clang_arg else None,
                inplace=not args.no_inplace,
                backup=not args.no_backup,
                emit_insertion_txt=args.emit_insertion_txt,
            )
            print(msg)
            if t_start is not None:
                t_end = time.time()
                print(f"[TIME] space押下→smart-insert直後: {t_end - t_start:.3f}s")
            if args.emit_insertion_txt:
                print("[INFO] insertion.txt:", args.emit_insertion_txt)

    if args.text:
        handle(args.text, None)
        return

    print("[INFO] Whisperモデル読み込み:", args.model)
    model = whisper.load_model(args.model)
    device = choose_input_device()

    print("\n=== 音声入力 V3 ===")
    while True:
        rec = record_with_space(device=device)
        if rec is None:
            break
        wav, t_start = rec
        txt = transcribe_ja(model, wav)
        handle(txt, t_start)


if __name__ == "__main__":
    main()