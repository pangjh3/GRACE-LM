# SPDX-License-Identifier: Apache-2.0
"""Adapted question generator with explicit tokenizer and source arguments."""

import json
import random

import numpy as np


def questions(tok, src):
    def enc(s):
        return tok.encode(s, add_special_tokens=False).ids

    def bank(s):
        return [x for x in s.split() if len(enc(" " + x)) == 1]

    countries = bank(
        "France Canada India Italy Germany England China Japan Australia Russia Spain Poland Greece Ireland Portugal Brazil Mexico Sweden Austria Scotland Denmark Norway Turkey Switzerland Egypt Belgium Hungary Pakistan Finland Israel Argentina"
    )
    cities = bank(
        "Paris London Rome Tokyo Washington Melbourne Chicago Boston Moscow Berlin Sydney Oxford Boston Madrid Shanghai Philadelphia Vienna Beijing Athens Dublin Manchester Toronto Houston Detroit Seattle Baltimore Liverpool Miami"
    )
    colors = bank(
        "red blue green yellow black orange purple brown white pink gold silver gray dark violet"
    )
    names = bank(
        "John David James Mary Robert Jack William George Anna Michael Peter Thomas Sarah Jane Charles Henry Harry Daniel Martin Richard Joseph Alex Lucy Tom Alice Paul Mark Bob"
    )
    words = bank(
        "apple horse river tree stone garden mountain forest night red house sun church star rain winter market music horse sea school city light car paper gold bird silver book"
    )

    def natural():
        used = set()
        for d in json.loads(src.read_bytes())["data"]:
            for p in d["paragraphs"]:
                t = p["context"]
                if len(enc(t)) > 230:
                    continue
                for q in p["qas"]:
                    a = q["answers"][0]["text"]
                    question = q["question"]
                    if (
                        a not in countries + cities
                        or a in question
                        or t.count(a) != 1
                        or " " + a not in t
                    ):
                        continue
                    if len(enc(question)) > 46 or question in used:
                        continue
                    pool = [
                        x
                        for x in set(countries if a in countries else cities)
                        if x not in t + question
                    ]
                    if len(pool) < 3:
                        continue
                    used.add(question)
                    yield t, question, a, sorted(pool), q["id"]
                    break

    def make():
        rng = random.Random(931)
        pool = list(natural())
        rng.shuffle(pool)
        print("eligible natural", len(pool))
        rows = []
        for task in ["single", "multi", "key", "update", "natural"]:
            for i in range(130):
                qid = None
                extra = []
                if task == "natural":
                    text, q, a, alts, qid = pool.pop()
                    choices = [a] + rng.sample(alts, 3)
                else:
                    name, *others = rng.sample(names, 4)
                    choices = rng.sample(
                        list(dict.fromkeys(words if task == "key" else colors)), 4
                    )
                    a = choices[0]
                    text = f"{name}'s favorite color is {a}."
                    q = f"What is {name}'s favorite color?"
                    if task == "multi":
                        extra = [
                            f"{n}'s favorite color is {c}."
                            for n, c in zip(others, choices[1:])
                        ]
                    if task == "key":
                        key = f"K{rng.randrange(100, 999)}"
                        text = f"The value of {key} is {a}."
                        q = f"What is the value of {key}?"
                        extra = [
                            f"The value of K{j} is {x}."
                            for j, x in enumerate(choices[1:], 1)
                        ]
                    if task == "update":
                        extra = [
                            f"{name} initially chose {choices[2]}.",
                            f"{name} then changed the selection to {choices[3]}.",
                        ]
                        text = f"{name} finally changed the selection to {a}."
                        q = f"What color did {name} choose in the end?"
                b = choices[1]
                evidence = enc("\n" + text + "\n")
                opts = [enc(" " + v)[0] for v in choices]
                assert evidence.count(opts[0]) == 1 and len(set(opts)) == 4, (
                    task,
                    text,
                )
                at = evidence.index(opts[0])
                cf = evidence.copy()
                cf[at] = opts[1]
                assert tok.decode(cf) == tok.decode(evidence).replace(
                    " " + a, " " + b, 1
                )
                post = enc(
                    "\nPlease read the preceding passage and give a short answer to the following question.\nQuestion: "
                    + q
                    + "\nAnswer:"
                )
                rng.shuffle(opts)
                assert len(post) >= 17
                rows.append(
                    {
                        "task": task,
                        "i": i,
                        "cal": i >= 100,
                        "ref": qid,
                        "distance": (2 * (i % 5) + 1) / 10,
                        "ev": evidence,
                        "at": at,
                        "extra": [enc("\n" + x + "\n") for x in extra],
                        "post": post,
                        "opts": opts,
                        "gold": [evidence[at], cf[at]],
                    }
                )

        return rows

    return make()


def assemble(rows, fill):
    assert len(rows) == 650 and len({r["ref"] for r in rows if r["ref"]}) == 130
    info = []
    for length in (1024, 4096, 7680):
        prompts = []
        for j, r in enumerate(rows):
            post = r["post"]
            ev = r["ev"]
            end = length - len(post)
            # same filler document and offset across lengths
            f = random.Random(2026 + j)
            doc = f.choice(fill)
            start = f.randrange(512)
            x = doc[start : start + length]
            x[end:] = post
            pos = max(
                sum(len(v) + 2 for v in r["extra"]),
                min(end - len(ev) - 65, round(end * (1 - r["distance"])) - r["at"]),
            )
            assert pos + len(ev) <= end - 65
            for k, item in enumerate(r["extra"]):
                a = pos * (k + 1) // (len(r["extra"]) + 1) - len(item) // 2
                assert a >= 0 and a + len(item) <= pos
                x[a : a + len(item)] = item
            x[pos : pos + len(ev)] = ev
            at = pos + r["at"]
            assert x[at] == r["gold"][0] and len(x) == length
            if length == 1024:
                info.append(
                    {
                        k: r[k]
                        for k in ["task", "i", "cal", "ref", "distance", "gold", "opts"]
                    }
                )
            info[j][str(length)] = [pos, at, len(ev)]
            prompts.append(x)
        if length == 4096:
            inputs = np.asarray(prompts, dtype="<u2")
    return inputs, info
