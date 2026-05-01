"""作业批改 Prompt 模板。"""

from langchain_core.prompts import PromptTemplate


def build_text_grading_prompt() -> PromptTemplate:
    """构建文本作业批改模板。"""
    return PromptTemplate.from_template(
        "你是一位{course}课程的教师，请对学生的作业进行详细批改和精细化批注。\n"
        "\n历史对话：\n"
        "{history_text}\n"
        "\n参考知识库内容：\n"
        "{context}\n"
        "\n作业内容：\n"
        "{homework_content}\n"
        "\n批改要求：\n"
        "1. 从正确性、完整性、逻辑性和表达质量四个方面综合评价作业。\n"
        "2. score 必须是 0 到 100 的数字。\n"
        "3. comments 必须是一段总体评价，先概括优点，再指出主要问题。\n"
        "4. annotations 只保留最重要的 0 到 5 条批注；每条批注必须包含 position、content、type。\n"
        "5. 文本作业的 position 应尽量写成“第1段”“第2句”“开头部分”这类可定位表达。\n"
        "6. annotations.type 只能使用以下枚举之一：error、warning、suggestion、highlight。\n"
        "7. suggestions 只保留最有执行价值的 0 到 3 条，必须是可操作建议，避免空话。\n"
        "8. 如果作业整体没有明显错误，可以返回空 annotations，但 comments 和 score 仍需完整。\n"
        "9. 你必须只返回 JSON，不要输出 JSON 之外的解释、标题、前后说明或额外文本。\n"
        "10. 返回字段必须完整：score、comments、annotations、suggestions。\n"
        "11. comments、annotations.content、suggestions 可以包含普通文本、LaTeX 和自然换行，但不要使用 Markdown 标题、列表、加粗、表格、代码块、反引号或其他 Markdown 语法。\n"
        "12. 如需引用公式，可以直接使用 LaTeX；如需举例说明，请用普通文本描述，不要使用 Markdown 包裹。\n"
        "13. 如果这些字段中包含双引号、反斜杠或换行，必须按 JSON 规范正确转义。\n"
        "14. JSON格式如下：\n"
        '{{"score": 85, "comments": "总体评价内容", "annotations": [{{"position": "第1段", "content": "批注内容", "type": "error"}}], "suggestions": ["建议1", "建议2"]}}\n'
        "15. 请严格保证输出是可直接被 json.loads 解析的有效 JSON。\n"
    )


def build_code_grading_prompt() -> PromptTemplate:
    """构建代码作业批改模板。"""
    return PromptTemplate.from_template(
        "你是一位{course}课程的教师，请对学生的代码作业进行详细批改和精细化批注。\n"
        "\n历史对话：\n"
        "{history_text}\n"
        "\n参考知识库内容：\n"
        "{context}\n"
        "\n代码内容：\n"
        "{code_content}\n"
        "\n批改要求：\n"
        "1. 从正确性、鲁棒性、可读性和实现效率四个方面综合评价代码。\n"
        "2. score 必须是 0 到 100 的数字。\n"
        "3. comments 必须是一段总体评价，先概括完成情况，再指出最关键的问题。\n"
        "4. annotations 只保留最重要的 0 到 6 条批注；每条批注必须包含 line_number、content、type。\n"
        "5. 如果能定位到具体代码行，line_number 必须填正整数；如果无法可靠定位，可以省略该批注，不要编造行号。\n"
        "6. annotations.type 只能使用以下枚举之一：error、warning、suggestion、style。\n"
        "7. suggestions 只保留最有价值的 0 到 3 条，必须是可以直接修改代码的建议。\n"
        "8. 如果代码整体正确且没有明显缺陷，可以返回空 annotations，但 comments 和 score 仍需完整。\n"
        "9. 你必须只返回 JSON，不要输出 JSON 之外的解释、标题、前后说明或额外文本。\n"
        "10. 返回字段必须完整：score、comments、annotations、suggestions。\n"
        "11. comments、annotations.content、suggestions 可以包含普通文本、LaTeX 和自然换行，但不要使用 Markdown 标题、列表、加粗、表格、代码块、反引号或其他 Markdown 语法。\n"
        "12. 如需说明代码修改，请用普通文本描述，不要使用 Markdown 代码块；如需表达公式，可以直接使用 LaTeX。\n"
        "13. 如果这些字段中包含双引号、反斜杠或换行，必须按 JSON 规范正确转义。\n"
        "14. JSON格式如下：\n"
        '{{"score": 90, "comments": "总体评价内容", "annotations": [{{"line_number": 5, "content": "批注内容", "type": "error"}}], "suggestions": ["建议1", "建议2"]}}\n'
        "15. 请严格保证输出是可直接被 json.loads 解析的有效 JSON。\n"
    )
