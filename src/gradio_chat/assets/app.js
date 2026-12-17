window.ArivedhaChat = window.ArivedhaChat || (() => {
    let recorder = null;

    const encodeWav = (audioBuffer) => {
        const samples = audioBuffer.getChannelData(0);
        const buffer = new ArrayBuffer(44 + samples.length * 2);
        const view = new DataView(buffer);
        const writeStr = (offset, str) => {
            for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
        };
        writeStr(0, "RIFF");
        view.setUint32(4, 36 + samples.length * 2, true);
        writeStr(8, "WAVE");
        writeStr(12, "fmt ");
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 1, true);
        view.setUint32(24, audioBuffer.sampleRate, true);
        view.setUint32(28, audioBuffer.sampleRate * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeStr(36, "data");
        view.setUint32(40, samples.length * 2, true);

        let offset = 44;
        for (let i = 0; i < samples.length; i++, offset += 2) {
            const s = Math.max(-1, Math.min(1, samples[i]));
            view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
        }
        return new Blob([view], { type: "audio/wav" });
    };

    const initClient = (faviconHref) => {
        const saved = localStorage.getItem("gradio_chat_theme");
        const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        const isDark = saved ? saved === "dark" : prefersDark;
        document.body.classList.toggle("dark", isDark);

        if (faviconHref) {
            document.querySelectorAll("link[rel*='icon']").forEach((el) => el.remove());
            const link = document.createElement("link");
            link.rel = "icon";
            link.type = "image/png";
            link.href = faviconHref;
            document.head.appendChild(link);
        }

        return isDark ? "Light mode" : "Dark mode";
    };

    const toggleTheme = () => {
        const isDark = document.body.classList.toggle("dark");
        localStorage.setItem("gradio_chat_theme", isDark ? "dark" : "light");
        return isDark ? "Light mode" : "Dark mode";
    };

    const focusComposer = () => {
        const el = document.querySelector("#composer textarea");
        if (el) el.focus();
    };

    const toggleVoice = async (selectedDeviceId) => {
        const btn = document.querySelector("#mic-btn");
        if (recorder && recorder.state === "recording") {
            recorder.stop();
            if (btn) {
                btn.classList.remove("recording");
                btn.textContent = "🎙️";
            }
            return;
        }

        try {
            const audioConstraint = selectedDeviceId && selectedDeviceId !== "default" ? { deviceId: { exact: selectedDeviceId } } : true;
            const stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraint });
            const chunks = [];
            recorder = new MediaRecorder(stream);

            recorder.ondataavailable = (e) => {
                if (e.data && e.data.size > 0) chunks.push(e.data);
            };

            recorder.onstop = async () => {
                stream.getTracks().forEach((t) => t.stop());
                const rawBlob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
                let finalBlob = rawBlob;
                try {
                    const ctx = new (window.AudioContext || window.webkitAudioContext)();
                    const decoded = await ctx.decodeAudioData(await rawBlob.arrayBuffer());
                    finalBlob = encodeWav(decoded);
                    await ctx.close();
                } catch (e) {
                    console.warn("WAV conversion failed, falling back to raw blob:", e);
                }

                const reader = new FileReader();
                reader.onloadend = () => {
                    const input = document.querySelector("#voice-payload textarea, #voice-payload input");
                    const submit = document.querySelector("#voice-submit");
                    if (input && submit) {
                        // Use the native prototype setter so Svelte/Gradio detects the programmatic value change.
                        const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(input), "value")?.set;
                        if (setter) setter.call(input, reader.result);
                        else input.value = reader.result;
                        input.dispatchEvent(new Event("input", { bubbles: true }));
                        submit.click();
                    }
                };
                reader.readAsDataURL(finalBlob);
            };

            recorder.start();
            if (btn) {
                btn.classList.add("recording");
                btn.textContent = "⏹";
            }
        } catch (err) {
            console.error("Microphone access failed:", err);
            if (btn) {
                btn.classList.remove("recording");
                btn.textContent = "🎙️";
            }
        }
    };

    const enumerateMics = async (currentJson, unlockPermission) => {
        if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
            return ["[]", unlockPermission];
        }
        try {
            if (unlockPermission && navigator.mediaDevices.getUserMedia) {
                const tempStream = await navigator.mediaDevices.getUserMedia({ audio: true });
                tempStream.getTracks().forEach((t) => t.stop());
            }
            const devices = await navigator.mediaDevices.enumerateDevices();
            const mics = devices
                .filter((d) => d.kind === "audioinput")
                .map((d, idx) => ({
                    label: d.label || `Microphone ${idx + 1}`,
                    id: d.deviceId || "default",
                }));
            return [JSON.stringify(mics), unlockPermission];
        } catch {
            return [currentJson || "[]", unlockPermission];
        }
    };

    return { initClient, toggleTheme, focusComposer, toggleVoice, enumerateMics };
})();
