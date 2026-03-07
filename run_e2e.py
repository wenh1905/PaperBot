"""End-to-end smoke test — hits real Semantic Scholar API + real LLM."""
import io
import logging
import sys
from datetime import datetime
from pathlib import Path

# Windows 终端默认 GBK 编码，无法显示 Unicode 化学符号，强制 UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)

from main import ResearchAgent
from src.core.reasoning import LiteratureAnalyzer
from src.core.report_generator import DraftingModule
from src.memory.vector_store import KnowledgeBase
from src.tools.retriever import SemanticScholarRetriever

# 输出目录：上级文件夹下的 PaperBot_Result
_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "PaperBot_Result"


def main() -> None:
    query = "exciton dynamics in 2D perovskites transient absorption"

    # 确保输出目录存在
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n=== Step 1: Init modules ===")
    retriever = SemanticScholarRetriever()
    analyzer = LiteratureAnalyzer()
    kb = KnowledgeBase()
    drafter = DraftingModule()

    print("\n=== Step 2: Research loop ===")
    agent = ResearchAgent(retriever, analyzer, kb)
    state = agent.run(query, max_iterations=2, output_dir=str(_OUTPUT_DIR))

    print(f"\n=== Step 3: Results ===")
    print(f"Papers collected: {len(state.collected_papers)}")
    print(f"Knowledge entries: {len(state.extracted_knowledge)}")
    print(f"Iterations: {state.iteration_count}")

    print("\n=== Step 4: Generate report ===")
    report = drafter.generate_report(state, kb)

    # 保存报告到文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = _OUTPUT_DIR / f"report_{timestamp}.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"\nReport saved to: {report_path}")
    print("\n" + report)


if __name__ == "__main__":
    main()
