"""مولّد تلقائياً — مكتبة ema_pytorch لـ APL.

مكتبة ema_pytorch للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية ema_pytorch، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

EMA_PYTORCH_FUNCS = {
    "يما_بيتورتش_بوست_هوك_يما_أول": "ema_pytorch.post_hoc_ema.first",
    "يما_بيتورتش_بوست_هوك_يما_افتراضي": "ema_pytorch.post_hoc_ema.default",
    "يما_بيتورتش_بوست_هوك_يما_ب_دوت_ب": "ema_pytorch.post_hoc_ema.p_dot_p",
    "يما_بيتورتش_بوست_هوك_يما_بوست_هوك_EMA": "ema_pytorch.post_hoc_ema.PostHocEMA",
    "يما_بيتورتش_بوست_هوك_يما_بوست_هوك_EMA_انسخ_بارامس_فروم_موديل_إلى_يما": "ema_pytorch.post_hoc_ema.PostHocEMA.copy_params_from_model_to_ema",
    "يما_بيتورتش_بوست_هوك_يما_بوست_هوك_EMA_انسخ_بارامس_فروم_يما_إلى_موديل": "ema_pytorch.post_hoc_ema.PostHocEMA.copy_params_from_ema_to_model",
    "يما_بيتورتش_بوست_هوك_يما_بوست_هوك_EMA_تشيكبوينت": "ema_pytorch.post_hoc_ema.PostHocEMA.checkpoint",
    "يما_بيتورتش_بوست_هوك_يما_بوست_هوك_EMA_حدّث": "ema_pytorch.post_hoc_ema.PostHocEMA.update",
    "يما_بيتورتش_بوست_هوك_يما_بوست_هوك_EMA_سينثيسيز_يما_موديل": "ema_pytorch.post_hoc_ema.PostHocEMA.synthesize_ema_model",
    "يما_بيتورتش_بوست_هوك_يما_جلب_مودول_ديفيك": "ema_pytorch.post_hoc_ema.get_module_device",
    "يما_بيتورتش_بوست_هوك_يما_ديفيسيبل_حسب": "ema_pytorch.post_hoc_ema.divisible_by",
    "يما_بيتورتش_بوست_هوك_يما_سولف_ويغتس": "ema_pytorch.post_hoc_ema.solve_weights",
    "يما_بيتورتش_بوست_هوك_يما_سيجما_ريل_إلى_جاما": "ema_pytorch.post_hoc_ema.sigma_rel_to_gamma",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA": "ema_pytorch.post_hoc_ema.KarrasEMA",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_انسخ_بارامس_فروم_موديل_إلى_يما": "ema_pytorch.post_hoc_ema.KarrasEMA.copy_params_from_model_to_ema",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_انسخ_بارامس_فروم_يما_إلى_موديل": "ema_pytorch.post_hoc_ema.KarrasEMA.copy_params_from_ema_to_model",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_تكرار_كل_يما_بارامس_اند_بوفيرس": "ema_pytorch.post_hoc_ema.KarrasEMA.iter_all_ema_params_and_buffers",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_جلب_بارامس_تكرار": "ema_pytorch.post_hoc_ema.KarrasEMA.get_params_iter",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_جلب_بوفيرس_تكرار": "ema_pytorch.post_hoc_ema.KarrasEMA.get_buffers_iter",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_حدّث": "ema_pytorch.post_hoc_ema.KarrasEMA.update",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_حدّث_موفينج_متوسط": "ema_pytorch.post_hoc_ema.KarrasEMA.update_moving_average",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_ريستور_يما_موديل_ديفيك": "ema_pytorch.post_hoc_ema.KarrasEMA.restore_ema_model_device",
    "يما_بيتورتش_بوست_هوك_يما_كاراس_EMA_يفال": "ema_pytorch.post_hoc_ema.KarrasEMA.eval",
    "يما_بيتورتش_بوست_هوك_يما_يكسيستس": "ema_pytorch.post_hoc_ema.exists",
    "يما_بيتورتش_بوست_هوك_يما_ينبلاك_انسخ": "ema_pytorch.post_hoc_ema.inplace_copy",
    "يما_بيتورتش_بوست_هوك_يما_ينبلاك_ليرب": "ema_pytorch.post_hoc_ema.inplace_lerp",
    "يما_بيتورتش_يما_بيتري_بيتورتش_EMA_بيتري": "ema_pytorch.ema_pytree_pytorch.EMAPytree",
    "يما_بيتورتش_يما_بيتري_بيتورتش_EMA_بيتري_انسخ_بارامس_فروم_بيتري_إلى_يما": "ema_pytorch.ema_pytree_pytorch.EMAPytree.copy_params_from_pytree_to_ema",
    "يما_بيتورتش_يما_بيتري_بيتورتش_EMA_بيتري_جلب_كورينت_ديكي": "ema_pytorch.ema_pytree_pytorch.EMAPytree.get_current_decay",
    "يما_بيتورتش_يما_بيتري_بيتورتش_EMA_بيتري_حدّث": "ema_pytorch.ema_pytree_pytorch.EMAPytree.update",
    "يما_بيتورتش_يما_بيتري_بيتورتش_EMA_بيتري_حدّث_موفينج_متوسط": "ema_pytorch.ema_pytree_pytorch.EMAPytree.update_moving_average",
    "يما_بيتورتش_يما_بيتري_بيتورتش_افتراضي": "ema_pytorch.ema_pytree_pytorch.default",
    "يما_بيتورتش_يما_بيتري_بيتورتش_ديفيسيبل_حسب": "ema_pytorch.ema_pytree_pytorch.divisible_by",
    "يما_بيتورتش_يما_بيتري_بيتورتش_ميب_كويرك_دتيب": "ema_pytorch.ema_pytree_pytorch.maybe_coerce_dtype",
    "يما_بيتورتش_يما_بيتري_بيتورتش_يكسيستس": "ema_pytorch.ema_pytree_pytorch.exists",
    "يما_بيتورتش_يما_بيتري_بيتورتش_ينبلاك_انسخ": "ema_pytorch.ema_pytree_pytorch.inplace_copy",
    "يما_بيتورتش_يما_بيتري_بيتورتش_ينبلاك_ليرب": "ema_pytorch.ema_pytree_pytorch.inplace_lerp",
    "يما_بيتورتش_يما_بيتورتش_EMA": "ema_pytorch.ema_pytorch.EMA",
    "يما_بيتورتش_يما_بيتورتش_EMA_أضف_إلى_وبتيميزير_بوست_ستيب_هوك": "ema_pytorch.ema_pytorch.EMA.add_to_optimizer_post_step_hook",
    "يما_بيتورتش_يما_بيتورتش_EMA_انسخ_بارامس_فروم_موديل_إلى_يما": "ema_pytorch.ema_pytorch.EMA.copy_params_from_model_to_ema",
    "يما_بيتورتش_يما_بيتورتش_EMA_انسخ_بارامس_فروم_يما_إلى_موديل": "ema_pytorch.ema_pytorch.EMA.copy_params_from_ema_to_model",
    "يما_بيتورتش_يما_بيتورتش_EMA_جلب_بارامس_تكرار": "ema_pytorch.ema_pytorch.EMA.get_params_iter",
    "يما_بيتورتش_يما_بيتورتش_EMA_جلب_بوفيرس_تكرار": "ema_pytorch.ema_pytorch.EMA.get_buffers_iter",
    "يما_بيتورتش_يما_بيتورتش_EMA_جلب_كورينت_ديكي": "ema_pytorch.ema_pytorch.EMA.get_current_decay",
    "يما_بيتورتش_يما_بيتورتش_EMA_حدّث": "ema_pytorch.ema_pytorch.EMA.update",
    "يما_بيتورتش_يما_بيتورتش_EMA_حدّث_موديل_ويث_يما": "ema_pytorch.ema_pytorch.EMA.update_model_with_ema",
    "يما_بيتورتش_يما_بيتورتش_EMA_حدّث_موفينج_متوسط": "ema_pytorch.ema_pytorch.EMA.update_moving_average",
    "يما_بيتورتش_يما_بيتورتش_EMA_ريستور_يما_موديل_ديفيك": "ema_pytorch.ema_pytorch.EMA.restore_ema_model_device",
    "يما_بيتورتش_يما_بيتورتش_EMA_فوروارد_يفال": "ema_pytorch.ema_pytorch.EMA.forward_eval",
    "يما_بيتورتش_يما_بيتورتش_EMA_يفال": "ema_pytorch.ema_pytorch.EMA.eval",
    "يما_بيتورتش_يما_بيتورتش_EMA_ينيت_يما": "ema_pytorch.ema_pytorch.EMA.init_ema",
    "يما_بيتورتش_يما_بيتورتش_افتراضي": "ema_pytorch.ema_pytorch.default",
    "يما_بيتورتش_يما_بيتورتش_جلب_مودول_ديفيك": "ema_pytorch.ema_pytorch.get_module_device",
    "يما_بيتورتش_يما_بيتورتش_ديفيسيبل_حسب": "ema_pytorch.ema_pytorch.divisible_by",
    "يما_بيتورتش_يما_بيتورتش_ميب_كويرك_دتيب": "ema_pytorch.ema_pytorch.maybe_coerce_dtype",
    "يما_بيتورتش_يما_بيتورتش_يكسيستس": "ema_pytorch.ema_pytorch.exists",
    "يما_بيتورتش_يما_بيتورتش_ينبلاك_انسخ": "ema_pytorch.ema_pytorch.inplace_copy",
    "يما_بيتورتش_يما_بيتورتش_ينبلاك_ليرب": "ema_pytorch.ema_pytorch.inplace_lerp",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_احذف_يما_مودول_هوكس": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.remove_ema_module_hooks",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_حدّث": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.update",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_حدّث_موديل_ويث_يما": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.update_model_with_ema",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_ريجيستير_يما_مودول_هوكس": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.register_ema_module_hooks",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_فوروارد": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.forward",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_فوروارد_ونلين": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.forward_online",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_فوروارد_يفال": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.forward_eval",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_غلاف_يفال": "ema_pytorch.ema_module_kwargs.EMAModuleWrapper.eval",
    "يما_بيتورتش_يما_مودول_كوارجس_EMA_مودول_كوارج_سبيك": "ema_pytorch.ema_module_kwargs.EMAModuleKwargSpec",
    "يما_بيتورتش_يما_مودول_كوارجس_افتراضي": "ema_pytorch.ema_module_kwargs.default",
    "يما_بيتورتش_يما_مودول_كوارجس_بارس_يما_مودول_كوارجس": "ema_pytorch.ema_module_kwargs.parse_ema_module_kwargs",
    "يما_بيتورتش_يما_مودول_كوارجس_جلب_سوبمودول": "ema_pytorch.ema_module_kwargs.get_submodule",
    "يما_بيتورتش_يما_مودول_كوارجس_نورماليز_يما_ارجس_كوارجس": "ema_pytorch.ema_module_kwargs.normalize_ema_args_kwargs",
    "يما_بيتورتش_يما_مودول_كوارجس_يدينتيتي": "ema_pytorch.ema_module_kwargs.identity",
}

EMA_PYTORCH_CONSTS = {
}

IMPORT_MODULES = ['ema_pytorch', 'ema_pytorch.ema_module_kwargs', 'ema_pytorch.ema_pytorch', 'ema_pytorch.ema_pytree_pytorch', 'ema_pytorch.post_hoc_ema']
IMPORT_CHECK = r"(?<![\w.])(?:ema_pytorch)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

EMA_PYTORCH_HELP = [
    "# ema_pytorch - مكتبة ema_pytorch للغة APL",
]

_EMA_PYTORCH_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _ema_pytorch_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in EMA_PYTORCH_CONSTS:
        return EMA_PYTORCH_CONSTS[word]
    if word in EMA_PYTORCH_FUNCS:
        return EMA_PYTORCH_FUNCS[word] + (open_paren or "")
    return match.group(0)


def EMA_PYTORCH_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _EMA_PYTORCH_TOKEN.sub(_ema_pytorch_replace, text)
