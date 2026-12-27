import { app } from "../../scripts/app.js";
const names = {"本地录音": "recording", "外接音频优先": "override_audio", "训练录音": "training_audio", "音频": "audio", "起点秒": "start_seconds", "时长秒_零为全部": "duration_0_all", "选取片段": "selection", "启用": "enabled", "分离模型": "model", "BS重叠次数": "bs_overlap", "HP强度": "hp_strength", "HP增强": "hp_tta", "人声": "vocals", "伴奏": "instrumental", "去混响模型": "echo_model", "强度": "strength", "增强": "tta", "湿声比例": "wet_mix", "干声": "dry_vocals", "降噪量dB": "reduction_db", "噪声底dB": "floor_db", "跟踪噪声": "track_noise", "低切Hz": "highpass_hz", "处理后人声": "clean_vocals", "静音阈值dB": "threshold_db", "最短分段ms": "min_length_ms", "分割间隔ms": "gap_ms", "保留静音ms": "keep_silence_ms", "最长秒": "max_seconds", "归一化": "normalize", "语音切片": "clips", "标注数据": "annotations", "中文识别结果": "transcript", "模式": "mode", "版本": "version", "参考片段_零为自动": "reference_0_auto", "校对_每行编号等于文本": "corrections", "训练集": "dataset", "参考试听": "preview", "声学与语义特征": "features", "特征": "features", "轮数": "epochs", "批量": "batch_size", "半精度": "fp16", "学习率": "learning_rate", "文本学习率倍率": "text_lr_ratio", "每隔几轮另存": "save_every", "上一步": "sovits_result", "角色权重": "weights", "角色名称": "character_name", "保存结果": "status", "角色模型": "checkpoint", "自选参考音": "reference_audio", "角色": "character", "参考音": "reference", "旋律跟随": "pitch_follow", "升降半音": "semitones", "中文识别辅助": "mandarin_asr", "分段秒": "chunk_seconds", "门限dB": "gate_db", "采样噪声": "noise_scale", "随机种子": "random_seed", "参考起点秒": "ref_start_seconds", "参考时长秒": "ref_duration_seconds", "角色人声": "converted_vocals", "人声增益dB": "vocal_db", "加入伴奏": "include_instrumental", "伴奏增益dB": "instrumental_db", "峰值上限dB": "ceiling_db", "混音": "mix", "SoVITS 训练结果": "sovits_result", "DPO": "DPO"};
const modes = {"仅校对": "Review only", "完整训练": "Full training", "仅训练 SoVITS": "SoVITS only"};
function migrate(value) {
    if (typeof value !== "string") return value;
    if (Object.hasOwn(modes, value)) return modes[value];
    return value.replace(/^独立版\//, "Portable/");
}
app.registerExtension({
    name: "GSVStudio.EnglishInputs",
    beforeConfigureGraph(graph) {
        for (const node of graph.nodes ?? []) {
            if (!node.type?.startsWith("GSVStudio")) continue;
            for (const port of [...(node.inputs ?? []), ...(node.outputs ?? [])]) {
                if (!Object.hasOwn(names,port.name)) continue;
                port.name = names[port.name];
                if (port.widget) port.widget.name = port.name;
                delete port.localized_name;
            }
            if (Array.isArray(node.widgets_values)) node.widgets_values = node.widgets_values.map(migrate);
            if (node.widgets_values_named) {
                node.widgets_values_named = Object.fromEntries(Object.entries(node.widgets_values_named)
                    .map(([k,v])=>[Object.hasOwn(names,k)?names[k]:k,migrate(v)]));
            }
        }
    }
});
