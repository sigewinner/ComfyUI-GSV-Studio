import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

async function selectRecording(node, file) {
    const picker = node.widgets.find(w => w.name === "file");
    if (!picker || !file || node.isUploading) return;
    node.isUploading = true;
    try {
        const form = new FormData();
        // Keep original files untouched. A non-ASCII name gets a readable local upload alias.
        const suffix = file.name.split(".").pop().toLowerCase();
        if (!/^(mp3|wav|ogg|flac|aac|opus|m4a|mp4|mkv)$/.test(suffix)) {
            throw new Error("Select a supported audio recording.");
        }
        const name = /^[\x20-\x7e]+$/.test(file.name) ? file.name : "Recording-" + Date.now() + "." + suffix;
        form.append("image",file,name);
        form.append("type","input");
        const response = await api.fetchApi("/upload/image", {method:"POST",body:form});
        if (!response.ok) throw new Error("Audio upload failed ("+response.status+").");
        const data = await response.json();
        const value = data.name;
        if (Array.isArray(picker.options.values) && !picker.options.values.includes(value)) {
            picker.options.values.push(value);
        }
        picker.value = value;
        picker.callback?.(value);
        node.graph?.change();
        node.setDirtyCanvas(true,true);
    } catch (error) {
        alert(error.message);
    } finally {
        node.isUploading = false;
    }
}

app.registerExtension({
    name:"GSVStudio.AudioPicker",
    nodeCreated(node) {
        if (!["GSVStudioInput","GSVPathRecording"].includes(node.comfyClass || node.type)) return;
        const open = () => {
            const picker = document.createElement("input");
            picker.type = "file";
            picker.accept = ".wav,.mp3,.aac,.m4a,.flac,.ogg,.opus,.mp4,.mkv";
            picker.onchange = () => selectRecording(node,picker.files?.[0]);
            picker.click();
        };
        node.addWidget("button","Upload audio",null,open,{serialize:false,socketless:true});
    }
});


// Some frontends create parameter sockets even for socketless widgets.
// Only touch these modular nodes and leave all linked ports intact.
function tidy(node) {
    if (!(node.comfyClass || node.type || "").startsWith("GSVPath")) return;
    for (let i=(node.inputs?.length ?? 0)-1; i>=0; --i) {
        const port=node.inputs[i];
        if (port.widget && port.link == null) node.removeInput(i);
    }
    for (const port of [...(node.inputs || []), ...(node.outputs || [])]) {
        port.localized_name = port.name;
        port.label = port.name;
    }
    for (const widget of node.widgets || []) {
        if (widget.type === "button" || !widget.name) continue;
        widget.options ??= {};
        widget.options.socketless = true;
        widget.label = widget.name.replaceAll("_", " ");
    }
}
app.registerExtension({
    name:"GSVStudio.ModularPorts",
    nodeCreated: tidy,
    loadedGraphNode: tidy
});
