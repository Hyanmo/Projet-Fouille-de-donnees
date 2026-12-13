"""Shared identities for the offline rule backend and the future model backend."""
ROLES = {
    'supervisor': ('主管', '确认请求范围、组织任务并审查证据与解释一致性。'),
    'data': ('数据工程师', '检查来源、质量、粒度、时间覆盖与统计口径。'),
    'sales': ('销售分析师', '解释销售变化、地区和品类异常及历史预测误差。'),
    'customer': ('客户分析师', '分析客户复购与队列观察窗口，不混淆留存和流失。'),
    'satisfaction': ('满意度分析师', '分析评分和配送分层，核对样本量与不确定性。'),
    'strategy': ('商业策略师', '综合已验证证据，提出带假设、风险和验证计划的建议。'),
}
