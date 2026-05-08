#!/usr/bin/env python3
"""LLM + 水质检测 高影响因子 SCI 论文检索工具 v2

使用 Semantic Scholar API，搜索大模型与水质检测交叉领域的论文，
按预置的高 IF 期刊列表过滤，输出 DOI、期刊、引用等元数据。

用法:
  python paper_fetcher.py                          # 默认模式 (8个查询, ~24s)
  python paper_fetcher.py --quick                  # 快速模式 (3个查询, ~9s)
  python paper_fetcher.py --comprehensive          # 全面模式 (18个查询, ~54s)
  python paper_fetcher.py --latest                 # 仅搜索今年论文
  python paper_fetcher.py --year 2025              # 指定年份
  python paper_fetcher.py --year-from 2024 --year-to 2026
  python paper_fetcher.py --category 水科学         # 按期刊类别过滤
  python paper_fetcher.py --if 10                  # 自定义 IF 阈值
  python paper_fetcher.py --format json            # JSON 输出
  python paper_fetcher.py --dry-run                # 仅预览查询计划
  python paper_fetcher.py --api-key YOUR_KEY        # 用 API Key 加速
  或设置环境变量: set SEMANTIC_SCHOLAR_API_KEY=YOUR_KEY
"""

import json
import csv
import sys
import time
import urllib.request
import urllib.parse
import urllib.error
import os
import argparse
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

# ═══════════════════════════════════════════════════════════════════
# 常量
# ═══════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JOURNALS_FILE = os.path.join(BASE_DIR, "journals.json")
OUTPUT_CSV = os.path.join(BASE_DIR, "papers_llm_water_quality.csv")
PROGRESS_FILE = os.path.join(BASE_DIR, ".paper_fetcher_progress.json")
PAPER_HISTORY_FILE = os.path.join(BASE_DIR, ".paper_history.json")

# Semantic Scholar 免费限额: 100 次 / 5 分钟 = 1 次 / 3 秒
SLEEP_FREE = 3.0
SLEEP_KEY = 0.5
DEFAULT_IF = 7.0
DEFAULT_LOOKBACK = 2  # 默认回溯年数
MAX_PER_QUERY = 100
BATCH_SIZE = 500

SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch"
FIELDS = "paperId,title,year,externalIds,publicationVenue,citationCount,authors"

# ═══════════════════════════════════════════════════════════════════
# 分层查询定义
# ═══════════════════════════════════════════════════════════════════

# Tier 1 — 精准 LLM/DL + 水质 (3 个, --quick / 默认)
TIER_1 = [
    ('"large language model" "water quality"', "LLM+水质"),
    ('"deep learning" "water quality detection"', "DL+水质检测"),
    ('"transformer" "water quality" prediction', "Transformer+水质"),
]

# Tier 2 — 扩展 ML + 水质 (5 个, 默认 / --comprehensive)
TIER_2 = [
    ('"machine learning" "water quality sensor"', "ML+水质传感器"),
    ('"water quality" LSTM prediction', "LSTM+水质预测"),
    ('"water quality" CNN prediction', "CNN+水质预测"),
    ('"water quality monitoring" "neural network"', "NN+监测"),
    ('"biosensor" "deep learning"', "生物传感器+DL"),
    ('"GPT" water quality', "GPT+水质"),
]

# Tier 3 — 参数/方法专项 (10 个, --comprehensive)
TIER_3 = [
    ('"water quality prediction" "random forest"', "RF+预测"),
    ('"water quality prediction" "XGBoost"', "XGB+预测"),
    ('"COD" water quality "machine learning"', "COD+ML"),
    ('"ammonia nitrogen" water "deep learning"', "氨氮+DL"),
    ('"dissolved oxygen" prediction "neural network"', "溶解氧+NN"),
    ('"electrochemical sensor" "machine learning" water', "电化学传感器+ML"),
    ('"heavy metal" detection water "deep learning"', "重金属检测+DL"),
    ('"chlorophyll-a" prediction water LSTM CNN', "叶绿素+预测"),
    ('"water quality index" "deep learning" prediction', "水质指数+DL"),
    ('"fluorescence detection" water quality "machine learning"', "荧光检测+ML"),
]

# ═══════════════════════════════════════════════════════════════════
# 数据类
# ═══════════════════════════════════════════════════════════════════

@dataclass
class JournalInfo:
    name: str
    issn_set: set[str]
    if_score: float
    category: str


# ═══════════════════════════════════════════════════════════════════
# JournalManager
# ═══════════════════════════════════════════════════════════════════

class JournalManager:
    def __init__(self, path: str):
        self._path = path
        self._issn_map: dict[str, JournalInfo] = {}
        self._name_map: dict[str, JournalInfo] = {}
        self._load()

    def _load(self):
        with open(self._path, "r", encoding="utf-8") as f:
            data = json.load(f)
        seen = set()
        for j in data["journals"]:
            name = j["name"]
            if name in seen:
                continue
            seen.add(name)
            info = JournalInfo(
                name=name,
                issn_set={str(i).upper().replace("-", "") for i in j.get("issn", [])},
                if_score=j["if"],
                category=j["category"],
            )
            self._name_map[info.name.lower()] = info
            for issn in info.issn_set:
                self._issn_map[issn] = info

    def match(self, paper: dict, if_threshold: float) -> Optional[JournalInfo]:
        venue = paper.get("publicationVenue") or {}
        if isinstance(venue, dict):
            for raw in venue.get("issn") or []:
                issn = str(raw).upper().replace("-", "")
                info = self._issn_map.get(issn)
                if info and info.if_score >= if_threshold:
                    return info
            name = (venue.get("name") or "").strip().lower()
            info = self._name_map.get(name)
            if info and info.if_score >= if_threshold:
                return info
        journal = paper.get("journal") or {}
        if isinstance(journal, dict):
            name = (journal.get("name") or "").strip().lower()
            info = self._name_map.get(name)
            if info and info.if_score >= if_threshold:
                return info
        return None

    def filter_by_category(self, category: str):
        self._issn_map = {k: v for k, v in self._issn_map.items() if v.category == category}
        self._name_map = {k: v for k, v in self._name_map.items() if v.category == category}

    @property
    def count(self) -> int:
        return len(set(j.name for j in self._name_map.values()))


# ═══════════════════════════════════════════════════════════════════
# QueryBuilder
# ═══════════════════════════════════════════════════════════════════

class QueryBuilder:
    # 模式 -> (tier1, tier2, tier3)
    MODES = {
        "quick": (True, False, False),
        "default": (True, True, False),
        "comprehensive": (True, True, True),
    }

    def __init__(self, mode: str = "default"):
        self._mode = mode

    def build(self) -> list[tuple[str, str]]:
        t1, t2, t3 = self.MODES.get(self._mode, self.MODES["default"])
        queries = []
        seen = set()
        if t1:
            queries.extend(TIER_1)
        if t2:
            queries.extend(TIER_2)
        if t3:
            queries.extend(TIER_3)
        unique = []
        for q, cat in queries:
            if q not in seen:
                seen.add(q)
                unique.append((q, cat))
        return unique


# ═══════════════════════════════════════════════════════════════════
# S2APIClient
# ═══════════════════════════════════════════════════════════════════

class S2APIClient:
    def __init__(self, api_key: Optional[str], journal_manager: JournalManager,
                 if_threshold: float):
        self._api_key = api_key
        self._jm = journal_manager
        self._if_thresh = if_threshold
        self._sleep = SLEEP_KEY if api_key else SLEEP_FREE

    def search_with_prefilter(self, query: str, year_param: str,
                               category: str = "") -> set[str]:
        """搜索并即时按期刊过滤，只返回匹配高 IF 期刊的 paperId。"""
        params = {
            "query": query,
            "limit": MAX_PER_QUERY,
            "fields": FIELDS,
            "year": year_param,
        }
        url = f"{SEARCH_URL}?{urllib.parse.urlencode(params)}"
        result = self._request(url)

        if not result or "data" not in result:
            return set()

        matched: set[str] = set()
        for paper in result["data"]:
            jinfo = self._jm.match(paper, self._if_thresh)
            if jinfo and (not category or jinfo.category == category):
                matched.add(paper["paperId"])
        return matched

    def get_batch_details(self, paper_ids: set[str]) -> list[dict]:
        if not paper_ids:
            return []
        id_list = list(paper_ids)
        all_details: list[dict] = []
        for i in range(0, len(id_list), BATCH_SIZE):
            chunk = id_list[i:i + BATCH_SIZE]
            body = json.dumps({"ids": chunk}).encode()
            params = urllib.parse.urlencode({"fields": FIELDS})
            url = f"{BATCH_URL}?{params}"
            result = self._request(url, data=body)
            if isinstance(result, list):
                all_details.extend(result)
            time.sleep(self._sleep)
        return all_details

    def _request(self, url: str, data: Optional[bytes] = None,
                 max_retries: int = 5) -> Optional[dict | list]:
        headers = {"User-Agent": "PaperFetcher/2.0"}
        if self._api_key:
            headers["x-api-key"] = self._api_key

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(url, data=data, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    wait = 5 * (2 ** attempt)
                    print(f"  ⚠ 限速(429), 等待 {wait}s…", file=sys.stderr)
                    time.sleep(wait)
                elif e.code in (500, 502, 503):
                    wait = 2 ** attempt
                    print(f"  ⚠ 服务器错误({e.code}), 重试 {attempt+1}/{max_retries}…",
                          file=sys.stderr)
                    time.sleep(wait)
                else:
                    print(f"  ✗ HTTP {e.code}", file=sys.stderr)
                    return None
            except Exception as e:
                print(f"  ✗ 请求失败: {e}", file=sys.stderr)
                if attempt < max_retries - 1:
                    time.sleep(2)
        return None


# ═══════════════════════════════════════════════════════════════════
# ResultProcessor
# ═══════════════════════════════════════════════════════════════════

class ResultProcessor:
    def __init__(self, papers: list[dict], journal_manager: JournalManager,
                 if_threshold: float):
        self._if_thresh = if_threshold
        enriched = []
        for p in papers:
            jinfo = journal_manager.match(p, if_threshold)
            if jinfo:
                enriched.append(self._enrich(p, jinfo))
        # 去重: paperId → DOI
        seen_ids: set[str] = set()
        seen_dois: set[str] = set()
        unique = []
        for p in enriched:
            pid = p.get("paperId", "")
            doi = p.get("doi", "")
            if pid in seen_ids:
                continue
            if doi and doi in seen_dois:
                continue
            seen_ids.add(pid)
            if doi:
                seen_dois.add(doi)
            unique.append(p)
        # 排序: 年份降序 → 引用降序
        unique.sort(key=lambda x: (x.get("year", 0) or 0, x.get("citations", 0) or 0),
                    reverse=True)
        self._papers = unique

    def _enrich(self, paper: dict, jinfo: JournalInfo) -> dict:
        doi = (paper.get("externalIds") or {}).get("DOI", "") or ""
        return {
            "paperId": paper.get("paperId", ""),
            "doi": doi,
            "title": (paper.get("title") or "").strip(),
            "journal": jinfo.name,
            "if": jinfo.if_score,
            "year": paper.get("year"),
            "citations": paper.get("citationCount", 0),
            "first_author": self._fmt_authors(paper),
            "url": f"https://doi.org/{doi}" if doi else "",
            "category": jinfo.category,
        }

    @staticmethod
    def _fmt_authors(paper: dict) -> str:
        authors = paper.get("authors") or []
        if not authors:
            return ""
        first = authors[0].get("name", "")
        return f"{first} et al." if len(authors) > 1 else first

    @property
    def papers(self) -> list[dict]:
        return self._papers

    @property
    def count(self) -> int:
        return len(self._papers)

    def category_stats(self) -> dict[str, int]:
        stats: dict[str, int] = {}
        for p in self._papers:
            cat = p["category"]
            stats[cat] = stats.get(cat, 0) + 1
        return dict(sorted(stats.items(), key=lambda x: -x[1]))

    def to_terminal(self, max_results: int = 100) -> str:
        if not self._papers:
            return "\n未找到匹配的论文。请尝试放宽年份范围或降低 IF 阈值。\n"

        top = self._papers[:min(max_results, len(self._papers))]
        lines = []

        # ── 高亮摘要 TOP 5 ──
        lines.append("")
        lines.append("-" * 72)
        lines.append("  Top 论文摘要")
        lines.append("-" * 72)
        for i, p in enumerate(top[:5]):
            lines.append(f"  #{i+1}  [{p['year']}] https://doi.org/{p['doi']}")
            lines.append(f"       {p['journal']} (IF {p['if']:.1f}) | 被引 {p['citations']} 次")
            title = p['title'][:90] + ("…" if len(p['title']) > 90 else "")
            lines.append(f'       "{title}"')
            lines.append(f"       {p['first_author']}")
            lines.append("")

        # ── 紧凑表格 ──
        lines.append("-" * 72)
        lines.append(f"  {'DOI':<34}  {'年':<5} {'期刊':<24} {'IF':<6} {'被引':<6}")
        lines.append("-" * 72)
        for p in top:
            lines.append(
                f"  {p['doi']:<34} "
                f"{str(p['year'] or '-'):<5} "
                f"{p['journal'][:22]:<24} "
                f"{p['if']:<6.1f} "
                f"{str(p['citations']):<6}"
            )
        lines.append("-" * 72)
        lines.append(f"  共 {len(self._papers)} 篇 | IF ≥ {self._if_thresh} | "
                     f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        return "\n".join(lines)

    def to_csv_rows(self) -> list[dict]:
        return self._papers

    def write_csv(self, path: str):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=[
                "doi", "title", "journal", "if", "year", "citations",
                "first_author", "url", "paper_id", "category"], extrasaction="ignore")
            w.writeheader()
            rows = []
            for p in self._papers:
                row = {**p}
                row["paper_id"] = row.pop("paperId", "")
                rows.append(row)
            w.writerows(rows)
        print(f"\n  CSV 已保存: {path}", file=sys.stderr)

    def to_json(self) -> str:
        return json.dumps(self._papers, ensure_ascii=False, indent=2)


# ═══════════════════════════════════════════════════════════════════
# 进度管理
# ═══════════════════════════════════════════════════════════════════

def save_progress(paper_ids: set[str]):
    with open(PROGRESS_FILE, "w") as f:
        json.dump({"paper_ids": list(paper_ids),
                    "timestamp": datetime.now().isoformat()}, f)


def load_progress() -> set[str]:
    try:
        with open(PROGRESS_FILE, "r") as f:
            data = json.load(f)
            return set(data.get("paper_ids", []))
    except (FileNotFoundError, json.JSONDecodeError):
        return set()


def load_paper_history() -> set[str]:
    """加载持久化的已检索论文 ID (跨会话去重)。"""
    try:
        with open(PAPER_HISTORY_FILE, "r") as f:
            data = json.load(f)
            return set(data.get("paper_ids", []))
    except (FileNotFoundError, json.JSONDecodeError):
        return set()


def save_paper_history(paper_ids: set[str]):
    """将新论文 ID 追加到历史文件。"""
    existing = load_paper_history()
    merged = existing | paper_ids
    with open(PAPER_HISTORY_FILE, "w") as f:
        json.dump({"paper_ids": sorted(merged),
                    "count": len(merged),
                    "updated": datetime.now().isoformat()}, f)


# ═══════════════════════════════════════════════════════════════════
# main
# ═══════════════════════════════════════════════════════════════════

def main():
    # 修复 Windows 终端 UTF-8 编码
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
            sys.stderr.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="LLM + 水质检测 高影响因子 SCI 论文检索 v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="免费获取 API Key: https://www.semanticscholar.org/product/api")

    # 时间范围
    date_group = parser.add_argument_group("时间范围")
    date_group.add_argument("--year-from", type=int, default=None, help="起始年份")
    date_group.add_argument("--year-to", type=int, default=None, help="结束年份")
    date_group.add_argument("--year", type=int, default=None, help="单年份快捷方式")
    date_group.add_argument("--latest", action="store_true", help="仅搜索今年")

    # 搜索范围
    scope_group = parser.add_argument_group("搜索范围")
    scope_group.add_argument("--quick", action="store_true", help="快速模式 (3 个精准查询, ~9s)")
    scope_group.add_argument("--comprehensive", action="store_true",
                              help="全面模式 (18 个查询, ~54s)")

    # 过滤
    filter_group = parser.add_argument_group("过滤条件")
    filter_group.add_argument("--if", type=float, default=DEFAULT_IF, dest="if_threshold",
                               help=f"影响因子阈值 (默认 {DEFAULT_IF})")
    filter_group.add_argument("--category", choices=[
        "综合", "ML/AI", "环境", "水科学", "传感器/检测", "遥感", "环境健康"],
        help="限定期刊类别")

    # 输出
    output_group = parser.add_argument_group("输出")
    output_group.add_argument("--format", choices=["csv", "json"], default="csv",
                               help="输出格式 (默认 csv)")
    output_group.add_argument("--output", type=str, default=None, help="输出文件路径")
    output_group.add_argument("--max-results", type=int, default=100,
                               help="终端显示最大结果数")

    # API
    api_group = parser.add_argument_group("API")
    api_group.add_argument("--api-key", default=None, help="Semantic Scholar API Key")

    # 其他
    misc_group = parser.add_argument_group("其他")
    misc_group.add_argument("--dry-run", action="store_true", help="仅显示查询计划")
    misc_group.add_argument("--resume", action="store_true", help="从上次中断恢复")
    misc_group.add_argument("--quiet", action="store_true", help="静默模式")
    misc_group.add_argument("--new-only", action="store_true",
                             help="仅显示此前未检索到的新论文 (自动排除历史记录)")

    args = parser.parse_args()

    # ── 解析时间范围 ──
    current_year = datetime.now().year
    if args.latest:
        year_from = year_to = current_year
    elif args.year:
        year_from = year_to = args.year
    else:
        year_from = args.year_from or (current_year - DEFAULT_LOOKBACK)
        year_to = args.year_to or current_year

    year_param = str(year_from) if year_from == year_to else f"{year_from}-{year_to}"

    # ── 解析搜索模式 ──
    if args.quick:
        mode = "quick"
    elif args.comprehensive:
        mode = "comprehensive"
    else:
        mode = "default"

    # ── API Key ──
    api_key = args.api_key or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    sleep_s = SLEEP_KEY if api_key else SLEEP_FREE
    if_threshold = args.if_threshold

    # ── Header ──
    print("=" * 70, file=sys.stderr)
    print("  LLM + 水质检测  高影响因子 SCI 论文检索 v2", file=sys.stderr)
    print(f"  时间: {year_param} | IF >= {if_threshold} | 模式: {mode}", file=sys.stderr)
    print(f"  API: {'Key' if api_key else '免费'} (间隔 {sleep_s}s) | Semantic Scholar", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    # ── 初始化组件 ──
    jm = JournalManager(JOURNALS_FILE)
    if args.category:
        jm.filter_by_category(args.category)
    print(f"  期刊: {jm.count} 本", file=sys.stderr)

    qb = QueryBuilder(mode=mode)
    client = S2APIClient(api_key, jm, if_threshold)
    queries = qb.build()

    if args.dry_run:
        print(f"\n  将执行 {len(queries)} 个查询:", file=sys.stderr)
        for q, cat in queries:
            print(f"    [{cat}] {q}", file=sys.stderr)
        print(f"\n  预估耗时: ~{len(queries) * sleep_s:.0f}s", file=sys.stderr)
        return

    # ── 论文历史去重 ──
    history_ids: set[str] = set()
    if args.new_only:
        history_ids = load_paper_history()
        if history_ids:
            print(f"  历史已检索: {len(history_ids)} 篇 (将自动排除)", file=sys.stderr)

    # ── Resume ──
    saved_ids: set[str] = set()
    if args.resume:
        saved_ids = load_progress()
        print(f"  从进度恢复: {len(saved_ids)} 个候选论文", file=sys.stderr)

    # ── 搜索 + 预过滤 ──
    print(f"\n  [1/3] 搜索中 ({len(queries)} 个查询)…", file=sys.stderr)
    all_paper_ids: set[str] = saved_ids.copy()
    seen_before: set[str] = set()

    try:
        for i, (query, cat) in enumerate(queries):
            if not args.quiet:
                print(f"    [{i+1}/{len(queries)}] {cat}: {query[:60]}…", file=sys.stderr)
            matched = client.search_with_prefilter(query, year_param, args.category or "")
            if args.new_only and history_ids:
                already_known = matched & history_ids
                seen_before |= already_known
                matched -= history_ids
            new = matched - all_paper_ids
            all_paper_ids |= matched
            if new and not args.quiet:
                print(f"      → +{len(new)} 新 (总计 {len(all_paper_ids)})", file=sys.stderr)
            time.sleep(sleep_s)
            if (i + 1) % 5 == 0 and all_paper_ids:
                save_progress(all_paper_ids)
    except KeyboardInterrupt:
        print(f"\n  ⚠ 已中断。保存 {len(all_paper_ids)} 个候选。--resume 可继续。\n",
              file=sys.stderr)
        save_progress(all_paper_ids)
        return

    if args.new_only and seen_before:
        print(f"  已排除 {len(seen_before)} 篇历史论文", file=sys.stderr)
    print(f"  预过滤后候选: {len(all_paper_ids)} 篇", file=sys.stderr)

    # ── 批量获取详情 ──
    print(f"\n  [2/3] 批量获取详情 ({len(all_paper_ids)} 篇, "
          f"{(len(all_paper_ids) + BATCH_SIZE - 1) // BATCH_SIZE} 批)…", file=sys.stderr)
    details = client.get_batch_details(all_paper_ids)

    # ── 处理 & 输出 ──
    print(f"\n  [3/3] 处理结果…", file=sys.stderr)
    rp = ResultProcessor(details, jm, if_threshold)

    # 终端输出
    print(rp.to_terminal(args.max_results))

    # 分类统计
    if rp.count > 0:
        print(f"\n  按类别:", file=sys.stderr)
        for cat, n in rp.category_stats().items():
            print(f"    {cat}: {n} 篇", file=sys.stderr)

    # 文件输出
    output_path = args.output or OUTPUT_CSV
    if args.format == "json":
        json_path = output_path if output_path.endswith(".json") else output_path.replace(".csv", ".json")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(rp.to_json())
        print(f"\n  JSON 已保存: {json_path}", file=sys.stderr)
    elif rp.count > 0:
        rp.write_csv(output_path)

    # 清理进度文件 + 更新论文历史
    if os.path.exists(PROGRESS_FILE):
        os.remove(PROGRESS_FILE)

    # 持久化: 将本次检索到的 paperId 加入历史，下次 --new-only 自动排除
    if all_paper_ids:
        save_paper_history(all_paper_ids)
        if not args.quiet:
            total_history = len(load_paper_history())
            print(f"  论文历史已更新 (累计 {total_history} 篇)", file=sys.stderr)

    return rp.papers


if __name__ == "__main__":
    main()
