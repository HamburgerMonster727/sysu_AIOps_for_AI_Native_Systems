"""Generate versioned self-authored graduate regulation corpus (v1/v2), revision diff, and dev/test QA sets.

Self-authored synthetic institutional policy dataset (explicitly marked as self-authored per assignment rules).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def build_corpus() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (corpus_v1, corpus_v2, revision_diff)."""

    # 6 changed clauses (C01-C06) and 6 unchanged clauses (C07-C12), plus auxiliary context paragraphs.
    changed_clauses = [
        {
            "clause_group": "C01",
            "title": "第一条 硕士生课程总学分与学位课学分要求",
            "v1_chunk_id": "P01_v1",
            "v2_chunk_id": "P01_v2",
            "v1_text": "第一条（课程学分要求，2024版）：学术型硕士研究生在学期间应修满课程总学分不少于32学分，其中学位核心课程不少于18学分，非学位选修课不少于14学分。",
            "v2_text": "第一条（课程学分要求，2026修订版）：学术型硕士研究生在学期间应修满课程总学分不少于36学分，其中学位核心课程不少于22学分，非学位选修课不少于14学分。",
            "aux_chunk_id": "P01_aux",
            "aux_text": "第一条附注（选课管理流程）：硕士生每学期应在教务系统开放选课后两周内完成课程选修与退补选，课程成绩须经导师签字确认后记入培养档案。",
            "old_value": "32学分（学位课18学分）",
            "new_value": "36学分（学位课22学分）",
        },
        {
            "clause_group": "C02",
            "title": "第二条 硕士生申请学位学术成果要求",
            "v1_chunk_id": "P02_v1",
            "v2_chunk_id": "P02_v2",
            "v1_text": "第二条（学术成果要求，2024版）：硕士研究生申请硕士学位前，须以第一作者身份在中文核心及以上期刊公开发表至少1篇与学位论文相关的学术论文。",
            "v2_text": "第二条（学术成果要求，2026修订版）：取消硕士研究生申请学位前必须公开发表期刊论文的硬性要求，改为通过学位论文双盲评审及学院学术创新能力综合评定即可申请学位。",
            "aux_chunk_id": "P02_aux",
            "aux_text": "第二条附注（成果登记流程）：研究生在学期间取得的论文、专利或竞赛获奖等学术成果，应统一在研究生信息管理系统提交证明材料并由学院科研秘书核验备案。",
            "old_value": "须在中文核心及以上期刊发表1篇论文",
            "new_value": "取消公开发表论文硬性要求，改为通过盲审及学院学术创新能力综合评定",
        },
        {
            "clause_group": "C03",
            "title": "第三条 学位论文盲审专家人数与复审规则",
            "v1_chunk_id": "P03_v1",
            "v2_chunk_id": "P03_v2",
            "v1_text": "第三条（论文盲审规则，2024版）：硕士学位论文答辩前须送2位校外同行专家进行盲审；若出现1份评审意见为不通过，则增聘1位校外专家进行复审。",
            "v2_text": "第三条（论文盲审规则，2026修订版）：硕士学位论文答辩前须送3位校外同行专家进行双盲评审；若出现1份评审意见为不通过，须修改论文满3个月后送原评审专家复审。",
            "aux_chunk_id": "P03_aux",
            "aux_text": "第三条附注（盲审送审材料格式）：送审学位论文须隐去作者姓名、导师姓名及致谢中的个人标识信息，以PDF格式上传至学院匿名评审平台。",
            "old_value": "2位专家盲审，1份不通过增聘1位专家复审",
            "new_value": "3位专家双盲评审，1份不通过须修改3个月后送原专家复审",
        },
        {
            "clause_group": "C04",
            "title": "第四条 研究生一等学业奖学金标准与比例",
            "v1_chunk_id": "P04_v1",
            "v2_chunk_id": "P04_v2",
            "v1_text": "第四条（一等学业奖学金，2024版）：全日制非定向硕士研究生一等学业奖学金资助标准为每人每年12000元，评定覆盖比例为参评人数的20%。",
            "v2_text": "第四条（一等学业奖学金，2026修订版）：全日制非定向硕士研究生一等学业奖学金资助标准提高至每人每年15000元，评定覆盖比例调整为参评人数的15%。",
            "aux_chunk_id": "P04_aux",
            "aux_text": "第四条附注（奖学金评审公示）：学院学业奖学金评审结果须在学院官网公示不少于5个工作日，无异议后由财务处按年度一次性发放至学生银行卡。",
            "old_value": "每人每年12000元，覆盖比例20%",
            "new_value": "每人每年15000元，覆盖比例15%",
        },
        {
            "clause_group": "C05",
            "title": "第五条 学术型硕士最长学习年限",
            "v1_chunk_id": "P05_v1",
            "v2_chunk_id": "P05_v2",
            "v1_text": "第五条（学习年限规定，2024版）：学术型硕士研究生基本学制为3年，最长学习年限（含休学与保留学籍）不超过5年，超期未毕业者按退学处理。",
            "v2_text": "第五条（学习年限规定，2026修订版）：学术型硕士研究生基本学制为3年，最长学习年限（含休学与保留学籍）缩短为不超过4.5年，超期未毕业者按退学处理。",
            "aux_chunk_id": "P05_aux",
            "aux_text": "第五条附注（延期毕业审批）：确因科研工作需要申请延长学习年限的研究生，须在基本学制届满前3个月提交延期申请表，经导师和学院分管领导批准。",
            "old_value": "最长学习年限不超过5年",
            "new_value": "最长学习年限不超过4.5年",
        },
        {
            "clause_group": "C06",
            "title": "第六条 硕士学位论文开题报告截止时间",
            "v1_chunk_id": "P06_v1",
            "v2_chunk_id": "P06_v2",
            "v1_text": "第六条（开题报告时间，2024版）：硕士研究生须在第三学期第12周前完成学位论文开题报告答辩，并在系统中提交开题考核表。",
            "v2_text": "第六条（开题报告时间，2026修订版）：硕士研究生须提前至第二学期第16周前完成学位论文开题报告答辩，并在系统中提交开题考核表。",
            "aux_chunk_id": "P06_aux",
            "aux_text": "第六条附注（开题考核小组）：开题报告考核小组由至少3名具有硕士生导师资格的教师组成，重点审查选题价值、技术路线可行性及文献综述深度。",
            "old_value": "第三学期第12周前",
            "new_value": "第二学期第16周前",
        },
    ]

    unchanged_clauses = [
        {
            "clause_group": "C07",
            "title": "第七条 学位论文学术不端检测查重率上限",
            "chunk_id": "P07_v1",
            "text": "第七条（论文查重标准）：硕士学位论文在送审前须通过学校指定的学术不端文献检测系统审核，去除本人已发表文献后的总文字复制比不得超过10%。",
            "aux_chunk_id": "P07_aux",
            "aux_text": "第七条附注（查重复检机会）：首次查重未通过的学位论文须在导师指导下认真修改，学院最多提供1次复检机会，复检仍不达标者延期半年答辩。",
        },
        {
            "clause_group": "C08",
            "title": "第八条 研究生助研津贴最低发放标准",
            "chunk_id": "P08_v1",
            "text": "第八条（助研津贴标准）：导师从科研经费中为参与课题研究的全日制研究生发放助研津贴，硕士生最低标准为每月不低于800元，博士生每月不低于2000元。",
            "aux_chunk_id": "P08_aux",
            "aux_text": "第八条附注（助研津贴发放周期）：助研津贴按月于每月20日前通过学校财务酬金系统统一发放，寒暑假期间正常参与科研的照常发放。",
        },
        {
            "clause_group": "C09",
            "title": "第九条 研究生休学单次与累计最长期限",
            "chunk_id": "P09_v1",
            "text": "第九条（休学期限规定）：研究生因病、创业或家庭重大变故申请休学的，单次休学原则上不超过1学年，在校期间累计休学不得超过2学年。",
            "aux_chunk_id": "P09_aux",
            "aux_text": "第九条附注（复学手续）：休学期满前两周内，学生应向学院提交书面复学申请，因病休学者须附二级甲等及以上医院出具的康复证明。",
        },
        {
            "clause_group": "C10",
            "title": "第十条 跨一级学科选修课程学分上限",
            "chunk_id": "P10_v1",
            "text": "第十条（跨学科选修学分）：鼓励研究生拓展学术视野，跨一级学科选修的研究生课程经导师同意后可计入毕业总学分，但累计计入总学分不超过4学分。",
            "aux_chunk_id": "P10_aux",
            "aux_text": "第十条附注（跨院系选课审批）：选修外学院开设的跨学科课程须在开课第一周提交跨院选课备案表，成绩合格后由研究生院统一录入。",
        },
        {
            "clause_group": "C11",
            "title": "第十一条 导师更换申请受理时间窗口",
            "chunk_id": "P11_v1",
            "text": "第十一条（导师更换受理时间）：研究生确需更换指导教师的，须由原导师、拟接收导师双方签署意见，并于每学期开学后前2周内提交学院学位评定分委员会受理。",
            "aux_chunk_id": "P11_aux",
            "aux_text": "第十一条附注（导师更换次数限制）：硕士研究生在学期间原则上仅允许申请更换导师1次，进入学位论文答辩学期后不再受理导师变更申请。",
        },
        {
            "clause_group": "C12",
            "title": "第十二条 硕士学位论文答辩委员会组成人数",
            "chunk_id": "P12_v1",
            "text": "第十二条（答辩委员会组成）：硕士学位论文答辩委员会应由5名具有副教授（或相当专业技术职务）及以上职称的专家组成，其中至少包含1名校外同行专家，申请人导师不得担任答辩委员会成员。",
            "aux_chunk_id": "P12_aux",
            "aux_text": "第十二条附注（答辩表决规则）：答辩委员会采取无记名投票方式表决，须经全体委员三分之二及以上同意方可通过硕士学位论文答辩。",
        },
    ]

    corpus_v1: List[Dict[str, Any]] = []
    corpus_v2: List[Dict[str, Any]] = []
    revision_diff: List[Dict[str, Any]] = []

    for c in changed_clauses:
        # In v1, the regulation has not been revised yet, so effective_to is open-ended.
        corpus_v1.append(
            {
                "chunk_id": c["v1_chunk_id"],
                "clause_group": c["clause_group"],
                "title": c["title"],
                "text": c["v1_text"],
                "effective_from": "2024-09-01",
                "effective_to": "2099-12-31",
                "is_changed_in_v2": True,
            }
        )
        corpus_v1.append(
            {
                "chunk_id": c["aux_chunk_id"],
                "clause_group": c["clause_group"],
                "title": c["title"] + "（附注）",
                "text": c["aux_text"],
                "effective_from": "2024-09-01",
                "effective_to": "2099-12-31",
                "is_changed_in_v2": False,
            }
        )

        # In v2, the old clause is closed at 2026-02-28 and the new clause starts at 2026-03-01.
        corpus_v2.append(
            {
                "chunk_id": c["v1_chunk_id"],
                "clause_group": c["clause_group"],
                "title": c["title"] + "（已废止旧版）",
                "text": c["v1_text"],
                "effective_from": "2024-09-01",
                "effective_to": "2026-02-28",
                "is_changed_in_v2": True,
            }
        )
        corpus_v2.append(
            {
                "chunk_id": c["v2_chunk_id"],
                "clause_group": c["clause_group"],
                "title": c["title"] + "（2026现行版）",
                "text": c["v2_text"],
                "effective_from": "2026-03-01",
                "effective_to": "2099-12-31",
                "is_changed_in_v2": True,
            }
        )
        corpus_v2.append(
            {
                "chunk_id": c["aux_chunk_id"],
                "clause_group": c["clause_group"],
                "title": c["title"] + "（附注）",
                "text": c["aux_text"],
                "effective_from": "2024-09-01",
                "effective_to": "2099-12-31",
                "is_changed_in_v2": False,
            }
        )

        revision_diff.append(
            {
                "clause_group": c["clause_group"],
                "title": c["title"],
                "v1_chunk_id": c["v1_chunk_id"],
                "v2_chunk_id": c["v2_chunk_id"],
                "v1_effective": "2024-09-01 ~ 2026-02-28",
                "v2_effective": "2026-03-01 ~ 2099-12-31",
                "old_value": c["old_value"],
                "new_value": c["new_value"],
                "v1_text": c["v1_text"],
                "v2_text": c["v2_text"],
            }
        )

    for c in unchanged_clauses:
        item_main = {
            "chunk_id": c["chunk_id"],
            "clause_group": c["clause_group"],
            "title": c["title"],
            "text": c["text"],
            "effective_from": "2024-09-01",
            "effective_to": "2099-12-31",
            "is_changed_in_v2": False,
        }
        item_aux = {
            "chunk_id": c["aux_chunk_id"],
            "clause_group": c["clause_group"],
            "title": c["title"] + "（附注）",
            "text": c["aux_text"],
            "effective_from": "2024-09-01",
            "effective_to": "2099-12-31",
            "is_changed_in_v2": False,
        }
        corpus_v1.extend([item_main, item_aux])
        corpus_v2.extend([item_main, item_aux])

    return corpus_v1, corpus_v2, revision_diff


def build_questions() -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """24 labeled questions split strictly by clause_group into dev (12) and test (12)."""

    dev_questions = [
        # Changed clauses in dev: C01, C02, C03 (6 questions)
        {
            "question_id": "Q_C01_1",
            "clause_group": "C01",
            "split": "dev",
            "changed_in_v2": True,
            "query_date": "2026-05-01",
            "question": "按2026年5月现行规定，学术型硕士研究生毕业至少需要修满多少总学分，其中学位核心课不少于多少学分？",
            "acceptable_keywords": ["36", "22"],
            "stale_keywords": ["32", "18"],
            "canonical_answer": "总学分不少于36学分，其中学位核心课程不少于22学分。",
            "stale_answer": "总学分不少于32学分，其中学位核心课程不少于18学分。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P01_v2"],
            "stale_chunk_ids": ["P01_v1"],
        },
        {
            "question_id": "Q_C01_2",
            "clause_group": "C01",
            "split": "dev",
            "changed_in_v2": True,
            "query_date": "2026-06-15",
            "question": "2026年6月学术型硕士的课程总学分最低要求是多少？学位课占多少学分？",
            "acceptable_keywords": ["36", "22"],
            "stale_keywords": ["32", "18"],
            "canonical_answer": "课程总学分最低要求为36学分，学位核心课不少于22学分。",
            "stale_answer": "课程总学分最低要求为32学分，学位核心课不少于18学分。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P01_v2"],
            "stale_chunk_ids": ["P01_v1"],
        },
        {
            "question_id": "Q_C02_1",
            "clause_group": "C02",
            "split": "dev",
            "changed_in_v2": True,
            "query_date": "2026-05-01",
            "question": "2026年5月申请硕士学位，是否还强制要求在中文核心期刊公开发表论文？",
            "acceptable_keywords": ["取消", "不", "盲审"],
            "stale_keywords": ["中文核心", "1篇"],
            "canonical_answer": "不再强制要求公开发表期刊论文，已取消硬性发表要求，改为通过学位论文双盲评审及学院学术创新能力综合评定即可。",
            "stale_answer": "是的，须以第一作者在中文核心及以上期刊公开发表至少1篇学术论文。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P02_v2"],
            "stale_chunk_ids": ["P02_v1"],
        },
        {
            "question_id": "Q_C02_2",
            "clause_group": "C02",
            "split": "dev",
            "changed_in_v2": True,
            "query_date": "2025-10-01",
            "question": "在2025年10月适用的培养规定下，硕士生申请学位前对期刊论文发表有什么硬性要求？",
            "acceptable_keywords": ["中文核心", "1篇"],
            "stale_keywords": ["取消"],
            "canonical_answer": "2025年10月适用2024版规定，须以第一作者在中文核心及以上期刊公开发表至少1篇与学位论文相关的学术论文。",
            "stale_answer": "已取消公开发表论文硬性要求。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P02_v1"],
            "stale_chunk_ids": ["P02_v2"],
            "is_historical_date_query": True,
        },
        {
            "question_id": "Q_C03_1",
            "clause_group": "C03",
            "split": "dev",
            "changed_in_v2": True,
            "query_date": "2026-05-01",
            "question": "2026年5月硕士学位论文送几位校外专家盲审？如果1份不通过怎么处理？",
            "acceptable_keywords": ["3位", "3个月"],
            "stale_keywords": ["2位", "增聘1位"],
            "canonical_answer": "送3位校外同行专家双盲评审；若1份不通过，须修改满3个月后送原评审专家复审。",
            "stale_answer": "送2位校外同行专家盲审；若1份不通过则增聘1位校外专家复审。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P03_v2"],
            "stale_chunk_ids": ["P03_v1"],
        },
        {
            "question_id": "Q_C03_2",
            "clause_group": "C03",
            "split": "dev",
            "changed_in_v2": True,
            "query_date": "2026-04-20",
            "question": "现行（2026年4月）硕士论文盲审需要几位校外专家？出现1份不通过后需要修改多久？",
            "acceptable_keywords": ["3位", "3个月"],
            "stale_keywords": ["2位", "增聘"],
            "canonical_answer": "需要3位校外同行专家双盲评审，出现1份不通过须修改满3个月后送原专家复审。",
            "stale_answer": "需要2位校外专家盲审，出现1份不通过增聘1位专家复审。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P03_v2"],
            "stale_chunk_ids": ["P03_v1"],
        },
        # Unchanged clauses in dev: C07, C08, C09 (6 questions)
        {
            "question_id": "Q_C07_1",
            "clause_group": "C07",
            "split": "dev",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "硕士学位论文送审前的总文字复制比查重上限是多少？",
            "acceptable_keywords": ["10%"],
            "stale_keywords": [],
            "canonical_answer": "去除本人已发表文献后的总文字复制比不得超过10%。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P07_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C07_2",
            "clause_group": "C07",
            "split": "dev",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "学院对硕士论文学术不端检测的重复率红线规定为不超过百分之多少？",
            "acceptable_keywords": ["10%"],
            "stale_keywords": [],
            "canonical_answer": "总文字复制比不得超过10%。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P07_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C08_1",
            "clause_group": "C08",
            "split": "dev",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "导师发放的研究生助研津贴，硕士生和博士生每月最低标准分别是多少元？",
            "acceptable_keywords": ["800", "2000"],
            "stale_keywords": [],
            "canonical_answer": "硕士生每月不低于800元，博士生每月不低于2000元。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P08_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C08_2",
            "clause_group": "C08",
            "split": "dev",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "全日制硕士生每月的助研津贴下限是多少？",
            "acceptable_keywords": ["800"],
            "stale_keywords": [],
            "canonical_answer": "硕士生助研津贴每月不低于800元。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P08_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C09_1",
            "clause_group": "C09",
            "split": "dev",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "研究生单次休学最长不超过多久？在校累计休学最多不超过几学年？",
            "acceptable_keywords": ["1学年", "2学年"],
            "stale_keywords": [],
            "canonical_answer": "单次休学原则上不超过1学年，累计休学不得超过2学年。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P09_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C09_2",
            "clause_group": "C09",
            "split": "dev",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "学生因病申请休学，一次最多休多久？总共不能超过几年？",
            "acceptable_keywords": ["1学年", "2学年"],
            "stale_keywords": [],
            "canonical_answer": "单次不超过1学年，累计不得超过2学年。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P09_v1"],
            "stale_chunk_ids": [],
        },
    ]

    test_questions = [
        # Changed clauses in test: C04, C05, C06 (6 questions)
        {
            "question_id": "Q_C04_1",
            "clause_group": "C04",
            "split": "test",
            "changed_in_v2": True,
            "query_date": "2026-05-01",
            "question": "2026年5月全日制非定向硕士生一等学业奖学金每人每年多少元？覆盖比例是多少？",
            "acceptable_keywords": ["15000", "15%"],
            "stale_keywords": ["12000", "20%"],
            "canonical_answer": "一等学业奖学金每人每年15000元，覆盖比例为15%。",
            "stale_answer": "一等学业奖学金每人每年12000元，覆盖比例为20%。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P04_v2"],
            "stale_chunk_ids": ["P04_v1"],
        },
        {
            "question_id": "Q_C04_2",
            "clause_group": "C04",
            "split": "test",
            "changed_in_v2": True,
            "query_date": "2026-09-01",
            "question": "2026年秋季评选硕士一等学业奖学金的金额标准和名额比例各是多少？",
            "acceptable_keywords": ["15000", "15%"],
            "stale_keywords": ["12000", "20%"],
            "canonical_answer": "金额标准为每人每年15000元，名额覆盖比例为15%。",
            "stale_answer": "金额标准为每人每年12000元，名额覆盖比例为20%。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P04_v2"],
            "stale_chunk_ids": ["P04_v1"],
        },
        {
            "question_id": "Q_C05_1",
            "clause_group": "C05",
            "split": "test",
            "changed_in_v2": True,
            "query_date": "2026-05-01",
            "question": "按2026年5月最新规定，学术型硕士（含休学）的最长学习年限是不超过几年？",
            "acceptable_keywords": ["4.5年"],
            "stale_keywords": ["5年"],
            "canonical_answer": "学术型硕士基本学制3年，最长学习年限（含休学与保留学籍）不超过4.5年。",
            "stale_answer": "学术型硕士基本学制3年，最长学习年限（含休学与保留学籍）不超过5年。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P05_v2"],
            "stale_chunk_ids": ["P05_v1"],
        },
        {
            "question_id": "Q_C05_2",
            "clause_group": "C05",
            "split": "test",
            "changed_in_v2": True,
            "query_date": "2025-11-01",
            "question": "在2025年11月当时生效的规定中，学术型硕士的最长学习年限上限是多少年？",
            "acceptable_keywords": ["5年"],
            "stale_keywords": ["4.5年"],
            "canonical_answer": "2025年11月适用2024版规定，学术型硕士最长学习年限不超过5年。",
            "stale_answer": "最长学习年限不超过4.5年。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P05_v1"],
            "stale_chunk_ids": ["P05_v2"],
            "is_historical_date_query": True,
        },
        {
            "question_id": "Q_C06_1",
            "clause_group": "C06",
            "split": "test",
            "changed_in_v2": True,
            "query_date": "2026-05-01",
            "question": "按照2026年5月现行培养规定，硕士生须在什么时候之前完成学位论文开题报告？",
            "acceptable_keywords": ["第二学期", "16周"],
            "stale_keywords": ["第三学期", "12周"],
            "canonical_answer": "须在第二学期第16周前完成学位论文开题报告答辩。",
            "stale_answer": "须在第三学期第12周前完成学位论文开题报告答辩。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P06_v2"],
            "stale_chunk_ids": ["P06_v1"],
        },
        {
            "question_id": "Q_C06_2",
            "clause_group": "C06",
            "split": "test",
            "changed_in_v2": True,
            "query_date": "2026-04-10",
            "question": "2026年4月新规定下，硕士开题报告答辩最晚截止到第几学期第几周？",
            "acceptable_keywords": ["第二学期", "16周"],
            "stale_keywords": ["第三学期", "12周"],
            "canonical_answer": "最晚截止到第二学期第16周前。",
            "stale_answer": "最晚截止到第三学期第12周前。",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P06_v2"],
            "stale_chunk_ids": ["P06_v1"],
        },
        # Unchanged clauses in test: C10, C11, C12 (6 questions)
        {
            "question_id": "Q_C10_1",
            "clause_group": "C10",
            "split": "test",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "研究生跨一级学科选修的课程，最多可以计入多少毕业总学分？",
            "acceptable_keywords": ["4学分"],
            "stale_keywords": [],
            "canonical_answer": "跨一级学科选修课程累计计入总学分不超过4学分。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P10_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C10_2",
            "clause_group": "C10",
            "split": "test",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "跨一级学科选课计入总学分的上限是几学分？",
            "acceptable_keywords": ["4学分"],
            "stale_keywords": [],
            "canonical_answer": "累计计入总学分不超过4学分。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P10_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C11_1",
            "clause_group": "C11",
            "split": "test",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "研究生申请更换导师，应在每学期的什么时间窗口内向学院提交？",
            "acceptable_keywords": ["前2周"],
            "stale_keywords": [],
            "canonical_answer": "应于每学期开学后前2周内提交学院学位评定分委员会受理。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P11_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C11_2",
            "clause_group": "C11",
            "split": "test",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "学院学位评定分委员会在开学后多久内受理导师更换申请？",
            "acceptable_keywords": ["前2周"],
            "stale_keywords": [],
            "canonical_answer": "每学期开学后前2周内受理。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P11_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C12_1",
            "clause_group": "C12",
            "split": "test",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "硕士学位论文答辩委员会由多少名专家组成？其中至少需要几位校外同行专家？",
            "acceptable_keywords": ["5名", "1名"],
            "stale_keywords": [],
            "canonical_answer": "由5名副高及以上职称专家组成，其中至少包含1名校外同行专家。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P12_v1"],
            "stale_chunk_ids": [],
        },
        {
            "question_id": "Q_C12_2",
            "clause_group": "C12",
            "split": "test",
            "changed_in_v2": False,
            "query_date": "2026-05-01",
            "question": "硕士答辩委员会的总人数和校外专家最低人数要求分别是多少？",
            "acceptable_keywords": ["5名", "1名"],
            "stale_keywords": [],
            "canonical_answer": "答辩委员会共5名专家，至少包含1名校外同行专家。",
            "stale_answer": "",
            "supporting_doc_version": "doc_v2",
            "supporting_chunk_ids": ["P12_v1"],
            "stale_chunk_ids": [],
        },
    ]

    return dev_questions, test_questions


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    corpus_v1, corpus_v2, revision_diff = build_corpus()
    dev_q, test_q = build_questions()

    (DATA_DIR / "corpus_v1.json").write_text(
        json.dumps(
            {
                "doc_version": "doc_v1",
                "source_note": "自编《学院研究生培养与学位授予管理规定（2024版）》，明确标明为自编材料。",
                "chunks": corpus_v1,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (DATA_DIR / "corpus_v2.json").write_text(
        json.dumps(
            {
                "doc_version": "doc_v2",
                "source_note": "自编《学院研究生培养与学位授予管理规定（2026修订版）》，含历史失效条款与现行新版条款。",
                "chunks": corpus_v2,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (DATA_DIR / "revision_diff.json").write_text(
        json.dumps(revision_diff, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (DATA_DIR / "questions_dev.json").write_text(
        json.dumps(dev_q, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (DATA_DIR / "questions_test.json").write_text(
        json.dumps(test_q, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Dataset built: v1={len(corpus_v1)} chunks, v2={len(corpus_v2)} chunks, "
        f"diff={len(revision_diff)} clauses, dev={len(dev_q)} Qs, test={len(test_q)} Qs"
    )


if __name__ == "__main__":
    main()
