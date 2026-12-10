"""Rebuild the Korean metrics supplement from the published, offline evidence."""

import argparse
import csv
import io
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile


NAMES = {"liver": "BioDEX 간", "haematologic": "BioDEX 혈액", "stackoverflow": "Stack Overflow"}
POLICIES = {"conservative": "100%", "retain_95": "95%"}


def check(actual, expected, where):
    if actual != expected:
        raise ValueError(f"{where}: {actual!r} != {expected!r}")


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def order(scores):
    if None in scores:
        return list(range(len(scores)))
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def maximum(scores):
    return None if None in scores else max(scores)


def pruned_ids(articles, threshold):
    return {a["_qid"] for a in articles if (value := maximum(a["scores"])) is not None and value < threshold}


def cutoff(articles, target):
    positives = [a for a in articles if a["gold_matches"]]
    maxima = sorted(value for a in positives if (value := maximum(a["scores"])) is not None)
    index = len(positives) - math.ceil(len(positives) * target)
    return maxima[min(index, len(maxima) - 1)]


def stats(values):
    values = list(values)
    return f"{statistics.mean(values):.2f} / {statistics.median(values):g}" if values else "—"


def ids(values):
    return ", ".join(map(str, sorted(values))) or "없음"


def report(panel, directory, archive):
    def read(path):
        return json.loads(archive.read(path))

    def timer(name):
        return float(archive.read(f"time/{name}.txt"))

    def pairs(n):
        output = defaultdict(list)
        for row in csv.DictReader(io.StringIO(archive.read(f"live/{n}/pairs.csv").decode())):
            output[int(row["_qid"])].append(labels.index(row["reaction"]))
        return {q: sorted(accepted) for q, accepted in output.items()}

    base = 3 if panel == "stackoverflow" else 4
    experiments = [1, 2, 3, 5] if base == 3 else [1, 2, 3, 4, 5]
    reference = read(f"test/{base}.json")
    labels = reference["reactions"]
    gold = {a["_qid"]: set(a["gold_matches"]) for a in reference["articles"]}
    positive = {q for q in gold if gold[q]}
    fixed = list(range(len(labels)))
    full = pairs(1)
    validation = read("validation.json")
    policies = json.loads((directory / "thresholds.json").read_bytes())["policies"]
    released = list(csv.DictReader(io.StringIO((directory / "results.csv").read_text(encoding="utf-8"))))
    keys = [(n, "live", "conservative" if n == 5 else "") for n in experiments]
    keys.extend((5, "replay", p) for p in POLICIES)
    check([(int(r["experiment"]), r["mode"], r["policy"]) for r in released], keys, "results.csv rows")
    title = NAMES[panel]
    sections = [f"# {title} 문서 선택·후보 순위·실행시간 상세 결과",
                f"Test 문서 {len(gold)}개 중 패널의 정답 라벨이 있는 문서는 {len(positive)}개입니다. "
                f"Validation은 {len(validation['articles']):,}개입니다. 고정 후보 순서는 {' → '.join(labels)}입니다.",
                "문서별 판정·점수·외부 타이머는 [증거 ZIP](../evidence.zip), 원본 위치와 해시는 "
                "[출처 목록](../sources.csv), 문서·라벨별 평가 지표는 [결과 CSV](../results.csv)에 있습니다. "
                f"이 작업의 5번은 {base}번과 같은 모델로 후보 라벨을 정렬하고 최고 점수가 임계값 미만인 문서를 생략합니다."]
    overlap, ranks, gates, gate_ids = [], [], [], []
    decisions, orders, matches, call_maps = {}, {}, {}, {}
    for (n, mode, policy), published in zip(keys, released):
        name = str(n) if mode == "live" else f"5 재생 {POLICIES[policy]}"
        score_number = base if mode == "replay" else n
        if n <= 2:
            candidate_orders = dict.fromkeys(gold, fixed)
            accepted = pairs(n)
            firsts = {q: accepted[q][0] + 1 for q in accepted}
            calls = {q: len(labels) if n == 1 else firsts.get(q, len(labels)) for q in gold}
            if n == 2:
                actual = [json.loads(line) for line in archive.read("live/2/early_stop_progress.jsonl").splitlines()]
                check(calls, {r["_qid"]: r["lm_calls"] for r in actual}, "experiment 2 calls")
            skipped = set()
        else:
            score = read(f"test/{score_number}.json")
            check(score["reactions"], labels, f"{name} label order")
            check({a["_qid"]: set(a["gold_matches"]) for a in score["articles"]}, gold, f"{name} gold")
            candidate_orders = {a["_qid"]: order(a["scores"]) for a in score["articles"]}
            if mode == "replay":
                replay = read(f"replay/{policy}.json")
                check(replay["source_manifest"]["experiment"], base, f"{name} replay source")
                records = replay["articles"]
            else:
                records = read(f"live/{n}/articles.json")
            check(sorted(a["_qid"] for a in records), sorted(gold), f"{name} cohort")
            accepted = {a["_qid"]: [labels.index(a["matched"])] for a in records if a["matched"] is not None}
            calls = {a["_qid"]: a["lm_calls"] for a in records}
            firsts = {q: calls[q] for q in accepted}
            skipped = {a["_qid"] for a in records if a["pruned"]}
            if n == 5:
                check(skipped, pruned_ids(score["articles"], policies[policy]["threshold"]), f"{name} gate")
        chosen = set(accepted)
        gold_rank = {q: min(candidate_orders[q].index(i) for i in gold[q]) + 1 for q in positive}
        if n >= 3:
            for record in records:
                qid = record["_qid"]
                check(record["first_gold_witness_rank"], gold_rank.get(qid), f"{name}/{qid} first gold")
                check(record["gold_positive"], qid in positive, f"{name}/{qid} gold")
                expected_calls = 0 if qid in skipped else len(labels)
                if qid in accepted:
                    expected_calls = candidate_orders[qid].index(accepted[qid][0]) + 1
                check(calls[qid], expected_calls, f"{name}/{qid} calls")
                if mode == "replay":
                    saved = [] if qid in skipped else matches[base].get(qid, [])
                    check(accepted.get(qid, []), saved, f"{name}/{qid} source decision")
        tp, fp, fn = len(chosen & positive), len(chosen - positive), len(positive - chosen)
        common = len(chosen.intersection(full))
        quality = [tp/len(chosen), tp/len(positive), 2*tp/(len(chosen)+len(positive))]
        agreement = [common/len(chosen), common/len(full), 2*common/(len(chosen)+len(full))]
        totals = [sum(calls.values()), len(chosen), tp, fp, fn, len(skipped), len(skipped & positive)]
        for key, val in zip(("calls", "n_selected", "tp", "fp", "fn", "pruned", "pruned_gold"), totals):
            check(int(published[key]), val, f"{name} {key}")
        for key, val in zip(("precision", "recall", "f1", "vs_full_precision", "vs_full_recall", "vs_full_f1"),
                            quality + agreement):
            check(float(published[key]), round(val, 4), f"{name} {key}")
        for key, seq in (("first_true_mean", firsts), ("first_gold_mean", gold_rank)):
            check(float(published[key]), round(statistics.mean(seq.values()), 2), f"{name} {key}")
        overlap.append([name, len(chosen), common, len(chosen)-common, len(full)-common,
                        *[f"{v:.4f}" for v in agreement]])
        ranks.append([name, stats(firsts.values()), stats(firsts[q] for q in chosen & positive),
                      stats(firsts[q] for q in chosen - positive), stats(gold_rank.values()),
                      sum(v == 1 for v in gold_rank.values()), sum(accepted[q][0] in gold[q] for q in chosen)])
        for k in (5, 10, 20):
            counts = [(len(gold[q].intersection(accepted.get(q, [])[:k])), len(gold[q])) for q in positive]
            total = len(positive)
            values = [math.fsum(h/min(k,g) for h,g in counts)/total, sum(h for h,_ in counts)/(k*total),
                      math.fsum(h/g for h,g in counts)/total, math.fsum(2*h/(k+g) for h,g in counts)/total]
            for prefix, val in zip(("rp", "p", "r", "f"), values):
                check(float(published[f"{prefix}{k}"]), round(val, 4), f"{name} {prefix}@{k}")
        if n == 5:
            old = set(matches[base])
            lost, gained = (old-chosen) & positive, (chosen-old) & positive
            gates.append([name, len(skipped), len(skipped & positive), f"{len(positive-skipped)} / {len(positive)}",
                          f"{len(old & skipped & positive)} / {len(lost - skipped)}",
                          f"{len(lost)} / {len(gained)}", f"{len((old-chosen)-positive)} / {len((chosen-old)-positive)}"])
            gate_ids.append([name, ids(skipped & positive), ids(lost), ids(gained)])
        if mode == "live":
            decisions[n], orders[n], matches[n], call_maps[n] = firsts, candidate_orders, accepted, calls

    rank_sections = ["## Full Join과의 선택 일치도 및 정답 라벨 순위",
                 "문서 P/R/F1은 데이터셋 정답을 기준으로 합니다. 아래 표의 P/R/F1은 Full Join의 선택 집합을 기준으로 같은 계산을 합니다. "
                 "재생 행의 호출은 저장 판정을 합산한 값이며 새 LLM 요청은 0회입니다.",
                 table(["실험","선택","1번과 공통","이 조건만","1번만","일치 P","일치 R","일치 F1"], overlap),
                 "순위 칸은 평균 / 중앙값입니다. 첫 True는 각 실행에서 선택한 문서를, 첫 정답은 생략된 문서를 포함한 모든 정답 양성 문서를 분모로 씁니다. "
                 "1번의 첫 True는 수락한 쌍에서 사후 복원했습니다. 마지막 두 열의 단위는 정답 양성 문서 수입니다.",
                 table(["실험","선택 전체 첫 True","선택 TP 첫 True","선택 FP 첫 True","첫 정답 후보","1위 후보 정답","첫 True 라벨 정답"],ranks),
                 "각 정답 양성 문서에서 상위 K개 반환 라벨 중 정답 개수를 구합니다. RP의 분모는 K와 해당 문서 정답 수의 최솟값, P의 분모는 K, R의 분모는 정답 수입니다. "
                 "F1은 문서별 P·R의 조화평균을 낸 뒤 모든 정답 양성 문서에서 평균냅니다. 조기 종료가 반환하는 라벨은 최대 한 개입니다. "
                 "검증 스크립트가 K = 5·10·20 각각의 RP/P/R/F1을 모두 재계산해 CSV의 소수점 네 자리와 대조합니다. [라벨별 결과](../results.csv)"]

    comparisons = []
    for a,b in dict.fromkeys([(1,2),(2,3),(2,4),(2,5),(base,5)]):
        if b not in experiments:
            continue
        A,B = set(matches[a]),set(matches[b])
        both = A & B
        diff = {q:call_maps[b][q]-call_maps[a][q] for q in gold}
        comparisons.append([f"{a} → {b}",len(both),f"{len(A-B)} / {len(B-A)}",
                            f"{statistics.mean(decisions[a][q] for q in both):.2f} → {statistics.mean(decisions[b][q] for q in both):.2f}",
                            f"{sum(diff.values()):+d}",f"{sum(diff[q] for q in positive):+d} / {sum(diff[q] for q in gold.keys()-positive):+d}"])
    sections += ["## 두 실행이 함께 선택한 문서",
                 "첫 True 평균은 양쪽이 선택한 동일 ID만 비교합니다. 호출 차이(뒤 실험 − 앞 실험)는 test 전체에서 구해 정답 양성·음성으로 나눴습니다.",
                 table(["비교","공통 선택","앞만 / 뒤만","공통 선택 첫 True 평균","호출 차이","정답 양성 / 음성의 호출 차이"],comparisons)]
    if panel == "liver":
        sections.append("2·3번 공통군에서 E5의 첫 True는 고정 순서보다 늦었습니다. "
                        "E5가 선택한 전체 문서에서 계산한 평균과 공통군 평균의 분모는 한 편 차이가 납니다.")
    elif panel == "haematologic":
        sections.append("2번과 3번이 선택한 문서는 같았습니다. E5가 줄인 70회 중 58회는 정답이 없는 문서에서 줄었습니다. "
                        "4번 BioLORD는 3번 E5보다 정답 후보를 앞세웠지만, 실제 수락한 후보는 더 늦게 나왔습니다.")
    else:
        sections.append("2·3번은 선택 수와 문서 F1이 같지만 각각 두 질문씩 다르게 선택했습니다. "
                        "두 실행에서 공통으로 선택한 155개만 보아도 E5 정렬에서 첫 수락 순위가 앞당겨졌습니다.")
    fixed_calls = {q:min(full[q])+1 if q in full else len(labels) for q in gold}
    scenario = []
    e5_delta = {}
    for n in [k for k in (3,4) if k in experiments]:
        changed = {q:min(orders[n][q].index(i) for i in full[q])+1 if q in full else len(labels) for q in gold}
        d = {q:changed[q]-fixed_calls[q] for q in gold}
        if n == 3:
            e5_delta = d
        scenario.append(["E5" if n == 3 else "BioLORD",sum(fixed_calls.values()),sum(changed.values()),
                         f"{sum(d.values()):+d}",f"{sum(d[q] for q in positive):+d} / {sum(d[q] for q in gold.keys()-positive):+d}"])
    sections += ["## Full Join 판정을 고정하고 순서만 바꾼 경우",
                 "1번의 수락 쌍과 각 정렬 모델의 test 점수를 문서 ID로 연결했습니다. 정렬된 후보에서 처음 만나는 수락 쌍까지 세고 수락 쌍이 없으면 10회로 셉니다. "
                 "이 사후 계산과 독립 70B 실측의 수치는 달라질 수 있습니다.",
                 table(["순서","고정 순서 호출","정렬 후 호출","차이","정답 양성 / 음성의 호출 차이"],scenario)]
    if panel == "liver":
        sections.append(f"1번이 선택한 {len(full)}편 중 {sum(v <= 2 for q,v in fixed_calls.items() if q in full)}편에서 고정 순서의 처음 두 후보 중 하나가 True였습니다. "
                        "간 1·2번 원본에는 입력 해시가 없어 3~5번과 같은 행 ID가 같은 논문을 가리킨다는 전제가 있습니다.")
    if panel == "stackoverflow":
        late = [q for q in full if labels[min(full[q])] in ("java","html")]
        sections.append(f"고정 순서의 첫 True가 java 또는 html인 {len(late)}개 질문이 E5 순절감 {-sum(e5_delta.values())}회 중 {-sum(e5_delta[q] for q in late)}회를 차지했습니다.")
    sections.extend(rank_sections)

    val_table = []
    for p,policy in policies.items():
        group = validation["articles"]
        threshold = cutoff(group, policy["target_retention"])
        check(threshold, policy["threshold"], f"{p} CPU threshold")
        skipped = pruned_ids(group, threshold)
        pos = {a["_qid"] for a in group if a["gold_matches"]}
        check((len(pos),len(skipped),len(skipped & pos)), (policy["n_positive"],policy["n_pruned"],policy["n_positive_pruned"]), p)
        val_table.append([POLICIES[p],f"{threshold:.9f}",len(group),len(skipped),f"{len(pos-skipped)} / {len(pos)}",
                          f"{len(pos-skipped)/len(pos):.2%}"])
    sections += ["## 문서 생략과 재판정",
                 "Validation 양성의 문서별 최대 점수로 임계값을 정합니다. Test에서 최고점이 임계값보다 작으면 생략합니다. "
                 "정답 보존율은 문서가 판정 단계에 남는 비율이며, 그 단계에서 70B가 실제 선택한 비율은 문서 recall에 반영됩니다.",
                 table(["정책","CPU 임계값","validation 전체","생략 전체","남긴 양성 / 전체 양성","양성 보존율"],val_table),
                 f"아래 기준은 {base}번 정렬 실측입니다. 5번 실측은 남긴 문서를 새로 판정했고, 재생은 기준 실험의 기존 판정을 사용했습니다.",
                 table(["5번 정책","생략","생략 양성","남긴 양성 / 전체","기준이 찾았던 양성 중 생략 / 통과 후 누락","양성 선택 감소 / 증가","음성 선택 감소 / 증가"],gates),
                 table(["5번 정책","생략 양성 ID","기준 대비 잃은 양성 ID","새로 찾은 양성 ID"],gate_ids)]
    if panel == "stackoverflow":
        skipped = pruned_ids(read("test/5.json")["articles"], policies["conservative"]["threshold"])
        changed = [q for q in sorted(gold.keys()-skipped) if call_maps[base][q]!=call_maps[5][q]]
        rows = [[q,call_maps[base][q],call_maps[5][q],
                 labels[matches[base][q][0]] if q in matches[base] else "미선택",
                 labels[matches[5][q][0]] if q in matches[5] else "미선택"] for q in changed]
        sections += [f"보수적 정책이 생략한 {len(skipped)}개의 기준 호출 합은 {sum(call_maps[base][q] for q in skipped)}회입니다. "
                     f"남긴 {len(gold)-len(skipped)}개 중 다음 {len(rows)}개에서 새 판정의 호출 수가 달라졌습니다.",
                     table(["질문 ID (_qid)","3번 호출","5번 호출","3번 수락","5번 수락"], rows)]
    gpu_tables(panel, base, experiments, read, timer, policies, published_rows=released, sections=sections)
    sections += ["## 재현", "저장소 루트에서 다음 명령을 실행하면 공개 원본과 결과 CSV에서 이 문서의 표를 다시 계산해 대조합니다.",
                 f"```bash\npython benchmarks/results/2026-12/verify.py {panel}\npython benchmarks/results/2026-12/verify_metrics.py {panel}\n```"]
    return "\n\n".join(sections) + "\n"


def gpu_tables(panel, base, experiments, read, timer, policies, published_rows, sections):
    stages = [("validation", "validation", "validation", "validation")]
    stages += [(f"test {n}",f"test/{n}",str(n),f"cpu_test_{n}") for n in experiments if n >= 3 and not (panel == "liver" and n == 5)]
    timing = []
    for name, cp, gp, ct in stages:
        cpu, gpu = read(cp+".json"), read("v100/"+gp+".json")
        for key in ("input_sha256","chunks_sha256","scorer","reactions","split"):
            check(cpu[key],gpu[key],f"{name} {key}")
        check(cpu["embedding_device"],"cpu",name)
        check(gpu["embedding_device"],"cuda:0",name)
        ca,ga = cpu["articles"],gpu["articles"]
        check([(a["_qid"],a["n_chunks"],a["gold_matches"]) for a in ca],
              [(a["_qid"],a["n_chunks"],a["gold_matches"]) for a in ga], f"{name} cohort")
        scores = [(a["scores"],b["scores"]) for a,b in zip(ca,ga)]
        max_diff = max(abs(x-y) for a,b in scores for x,y in zip(a,b) if x is not None and y is not None)
        gpu_timer = "v100_validation" if gp == "validation" else "v100_test_"+gp
        timing.append([name,f"{len(ca):,} / {sum(a['n_chunks'] for a in ca):,}",f"{timer(ct):.2f} / {timer(gpu_timer):.2f}",
                       f"{cpu['embedding_time_s']:.2f} / {gpu['embedding_time_s']:.2f}",
                       sum(order(a)!=order(b) for a,b in scores), f"{sum(a.count(None) for a,b in scores)} / {sum(b.count(None) for a,b in scores)}",f"{max_diff:.3g}"])
    parity = []
    gpu_test = base if panel == "liver" else 5
    for p,policy in policies.items():
        gpu_cut = cutoff(read("v100/validation.json")["articles"],policy["target_retention"])
        c = pruned_ids(read("test/5.json")["articles"],policy["threshold"])
        g = pruned_ids(read(f"v100/{gpu_test}.json")["articles"],gpu_cut)
        parity.append([POLICIES[p],f"{policy['threshold']:.9f}",f"{gpu_cut:.9f}",f"{len(c)} / {len(g)}",len(c^g)])
    sections += ["## CPU·V100 점수와 생략 대상",
                 "각 단계에서 입력·조각 해시, 모델 설정, 라벨, 문서 ID와 정답을 대조했습니다. 외부 시간은 점수 명령의 시작부터 JSON 저장까지, 내부 시간은 점수 생성기가 기록한 값입니다. "
                 "라벨 순서 변경은 기기 간 후보 정렬이 하나라도 다른 문서 수입니다.",
                 table(["단계","문서 / 조각","외부 초 CPU / V100","내부 초 CPU / V100","순서 변경 문서","null CPU / V100","최대 절대 점수차"],timing),
                 "기기별 validation 점수에서 정책별 임계값을 각각 구한 뒤 같은 기기의 test 점수로 생략 ID를 계산했습니다.",
                 table(["정책","CPU 임계값","V100 임계값","생략 수 CPU / V100","생략 ID 대칭차"],parity)]
    clocks, totals = [], {}
    for n in experiments:
        whole = timer(f"live_{n}")
        val,cal = (timer("validation"),timer("calibrate")) if n == 5 else (0,0)
        test = whole-val-cal
        cpu = timer(f"cpu_test_{n}") if n >= 3 else 0
        gpu = timer(f"v100_test_{gpu_test if n == 5 else n}") if n >= 3 else 0
        test_gpu = test-cpu+gpu
        row = next(r for r in published_rows if r["mode"]=="live" and int(r["experiment"])==n)
        for key,value in (("wall_s",whole),("test_cpu_s",test),("test_v100_s",test_gpu)):
            check(float(row[key]),round(value,2),f"{n} {key}")
        llm = timer(f"llm_{n}") if n >= 3 else None
        remainder = test-cpu-llm if llm is not None else None
        f2 = lambda x: f"{x:.2f}"
        clocks.append([n,f2(whole),f"{val:.2f} / {cal:.2f}" if n == 5 else "—",
                       f2(test),f"{cpu:.2f} / {gpu:.2f}" if n >= 3 else "—",f2(test_gpu),
                       f2(llm) if llm is not None else "—",f2(remainder) if remainder is not None else "—"])
        totals[n] = [whole,test,test_gpu]
    sections += ["## 실측과 test 시간 추정",
                 "5번의 CPU test는 전체 실측에서 validation 점수 생성과 임계값 계산의 외부 시간을 차감한 추정입니다. "
                 "V100 test는 CPU test에서 CPU test 점수 시간을 빼고 70B가 내려간 상태에서 잰 V100 점수 시간을 더했습니다. "
                 "1·2번은 전체 실측을 그대로 씁니다. 잔여 시간은 CPU test에서 CPU test 점수와 LLM 단계 외부 타이머를 뺀 차이입니다.",
                 table(["실험","전체 실측(초)","validation / 보정","CPU test","test 점수 CPU / V100","V100 대입 test","LLM 단계","잔여 시간"],clocks),
                 table(["시간 기준","빠른 순서","1·2위 차이(초)"],[[label," → ".join(map(str,ordered)),f"{totals[ordered[1]][i]-totals[ordered[0]][i]:.2f}"]
                       for i,label in enumerate(("전체 실측","준비 제외 CPU test","준비 제외 V100 대입 test"))
                       for ordered in [sorted(experiments,key=lambda n:totals[n][i])]]),
                 "조건별 실측은 1회입니다. 70B와 임베딩이 GPU를 공유할 때의 처리 시간 및 변동 폭은 이 대입 추정으로 확인할 수 없습니다."]
    if panel == "liver":
        sections.append("간 5번의 V100 전용 test 점수가 없어 4번 BioLORD V100 기록으로 문서 생략 대조와 시간 대입을 했습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",choices=NAMES)
    parser.add_argument("--results-dir",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--write",action="store_true",help="regenerate the report instead of checking it")
    args = parser.parse_args()
    directory = args.results_dir / args.panel
    with ZipFile(directory / "evidence.zip") as archive:
        rendered = report(args.panel,directory,archive)
    output = directory / "details" / "metrics.ko.md"
    if args.write:
        output.parent.mkdir(exist_ok=True)
        output.write_bytes(rendered.encode("utf-8"))
    else:
        check(output.read_text(encoding="utf-8") == rendered,True,f"{output} differs; regenerate with --write")
    print(f"{args.panel}: detailed metrics {'generated' if args.write else 'verified'}")


if __name__ == "__main__":
    main()
