# [SYN fix] 合成の規則を直して、2段の問題を作り直す（[SYN count] と同じセッションで。auto-wiki-qa の読み込みはやり直さない。数分）
#  ① 置き換える E は「独立した語」のときだけ: Sudachi の語の切れ目と一致し、直後が助詞、直前が名詞・接頭辞・接尾辞でない
#     （「東京大学」の中の「東京」、「早坂文雄記念館」の中の「早坂文雄」などは置き換えない）。『E』のように括弧で囲まれていれば括弧ごと置き換える
#  ② 答えは短い名詞句だけ: 2〜15字・句読点なし・（記事名でなければ）動詞・助動詞を含まず、最後が名詞・接尾辞
#  ③ 行って戻る問題を除く（例:「Xの夫の妻は？」→ X）: 最終の答え C の記事が起点 T1・C と T1 の名前が同じ／一方が他方を含む・C が問題文に出てくる
#  最後に Drive に保存する（中身は表示しない）
import re, json, os, random, collections
try:
    from sudachipy import Dictionary, Tokenizer
except ImportError:
    raise ImportError("先に !pip install -q sudachipy==0.6.11 sudachidict-core==20260428 を実行すること")
_SD = Dictionary().create()
_SDM = Tokenizer.SplitMode.C
SYN_OUT = "/content/drive/MyDrive/LLM講座最終コンペ_work/syn/syn_awq.jsonl"


def _ms(s):
    return [(m.surface(), m.part_of_speech(), m.begin(), m.end()) for m in _SD.tokenize(s, _SDM)]


def short_answer(a):
    g = norm(a)
    if not (2 <= len(g) <= 15) or re.search(r"[。、，,!！?？]", a):
        return False
    if art_of(a) is not None:          # 記事名（作品名など）はそのまま認める
        return True
    ms = _ms(nospace(a))
    if not ms or any(p[0] in ("動詞", "助動詞") for _, p, _, _ in ms):
        return False
    return ms[-1][1][0] in ("名詞", "接尾辞") or ms[-1][0][-1:] in "」』)）"


def replace_bridge(s2, key, np_):
    # 問題2の質問文 s2 の中の E（key）を np_ に置き換える。独立した語でなければ (None, 理由)
    pos = s2.lower().find(key)
    if pos < 0:
        return None, "E が質問文に見つからない"
    a, z = pos, pos + len(key)
    ms = _ms(s2)
    if a not in {b for _, _, b, _ in ms} or z not in {e for _, _, _, e in ms}:
        return None, "E が別の語の一部"
    if a > 0 and z < len(s2) and s2[a - 1] in "「『" and s2[z] in "」』":
        a, z = a - 1, z + 1
    nxt = next((t for t in ms if t[2] == z), None)
    if nxt is None or nxt[1][0] != "助詞":
        return None, "E の直後が助詞でない"
    prv = next((t for t in ms if t[3] == a), None)
    if prv is not None and prv[1][0] in ("名詞", "接頭辞", "接尾辞"):
        return None, "E の直前が名詞"
    return s2[:a] + np_ + s2[z:], None


t0 = time.time()
cnt3 = collections.Counter()
per_e = collections.Counter()
AWQ_SYN = []
for i in order:
    t1 = ART_ROW[i]
    if t1 is None:
        continue
    e = art_of(AA[i])
    if e is None or e == t1:
        continue
    m = _Q1.match(nospace(QQ[i]))
    if not m:
        continue
    np_ = m.group("stem") + (_NOUN[m.group("w")] if m.group("p") == "のは" else "")
    if len(np_) < 4 or norm(AA[i]) in norm(np_) or not Q2_BY_ART.get(e) or per_e[e] >= SYN_PER_E:
        continue
    t1k = TKEY[t1]
    for j in Q2_BY_ART[e]:
        c = clean(AA[j])
        gc_ = norm(c)
        if not short_answer(c):
            cnt3["除外: 答えが短い名詞句でない（②）"] += 1
            continue
        newq, why = replace_bridge(nospace(QQ[j]), TKEY[e], np_)
        if newq is None:
            cnt3["除外: " + why + "（①）"] += 1
            continue
        if (art_of(c) == t1 or (len(t1k) >= 2 and (t1k in gc_ or gc_ in t1k)) or gc_ in norm(newq)
                or gc_ == norm(AA[i])):
            cnt3["除外: 行って戻る・答えが問題文にある（③）"] += 1
            continue
        if gc_ in norm(awq[i]["text"]) or (len(t1k) >= 2 and t1k in norm(awq[j]["text"])):
            cnt3["除外: 抜け道あり"] += 1
            continue
        AWQ_SYN.append({"question": newq, "answer": c, "bridge": clean(AA[i]), "head": np_ + "は？",
                        "t1": t1, "e": e, "i": i, "j": j})
        per_e[e] += 1
        cnt3["採用"] += 1
        break
print("[SYN fix] %.0f s" % (time.time() - t0))
for k in sorted(cnt3):
    print("  %-45s %d" % (k, cnt3[k]))
print("  橋渡しの記事 E の種類 %d / 起点の記事 T1 の種類 %d / 質問文の平均文字数 %.1f / 答えの平均文字数 %.1f" % (
    len({x["e"] for x in AWQ_SYN}), len({x["t1"] for x in AWQ_SYN}),
    np.mean([len(x["question"]) for x in AWQ_SYN]) if AWQ_SYN else 0,
    np.mean([len(norm(x["answer"])) for x in AWQ_SYN]) if AWQ_SYN else 0))

smp = random.Random(SEED + 1).sample(AWQ_SYN, min(SYN_SAMPLE, len(AWQ_SYN)))
ok = collections.Counter()
for x in smp:
    d1 = find_chunk(x["t1"], norm(x["bridge"]))
    d2 = find_chunk(x["e"], norm(x["answer"]))
    ok["両方あり・抜け道なし"] += (d1 is not None and d2 is not None and norm(x["answer"]) not in d1
                              and not (len(TKEY[x["t1"]]) >= 2 and TKEY[x["t1"]] in d2))
print("[SYN fix] 標本 %d 問で、コーパスに両方の根拠があり抜け道なし: %d（%.0f%%）" % (
    len(smp), ok["両方あり・抜け道なし"], 100 * ok["両方あり・抜け道なし"] / max(1, len(smp))))

os.makedirs(os.path.dirname(SYN_OUT), exist_ok=True)
with open(SYN_OUT, "w", encoding="utf-8") as f:
    for x in AWQ_SYN:
        f.write(json.dumps({"q_id": "syn_%07d_%07d" % (x["i"], x["j"]), "question": x["question"], "answer": x["answer"],
                            "bridge": x["bridge"], "head": x["head"], "q1": clean(QQ[x["i"]]), "q2": clean(QQ[x["j"]]),
                            "t1": ART_TITLES[x["t1"]], "e": ART_TITLES[x["e"]]}, ensure_ascii=False) + "\n")
print("[SYN fix] %d 問を保存: %s" % (len(AWQ_SYN), SYN_OUT))
# 手元で確かめる: show_syn("awq")（[SYN count] の関数。作り直した AWQ_SYN を表示する）
