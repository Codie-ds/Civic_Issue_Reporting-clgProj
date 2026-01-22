document.addEventListener('DOMContentLoaded', () => {
    // 1. Theme Toggle Logic
    const themeBtn = document.getElementById('theme-toggle');
    const darkIcon = document.getElementById('theme-toggle-dark-icon');
    const lightIcon = document.getElementById('theme-toggle-light-icon');

    const updateIcons = () => {
        if (document.documentElement.classList.contains('dark')) {
            darkIcon.classList.add('hidden');
            lightIcon.classList.remove('hidden');
        } else {
            darkIcon.classList.remove('hidden');
            lightIcon.classList.add('hidden');
        }
    }
    updateIcons();

    themeBtn.addEventListener('click', () => {
        document.documentElement.classList.toggle('dark');
        const isDark = document.documentElement.classList.contains('dark');
        localStorage.setItem('color-theme', isDark ? 'dark' : 'light');
        updateIcons();
    });

    // 2. Camera & GPS Logic (Report Page Only)
    const video = document.getElementById('video');
    const photoPreview = document.getElementById('photo-preview');
    const startBtn = document.getElementById('start-camera');
    const captureBtn = document.getElementById('capture-photo');
    const locInput = document.getElementById('location-input');
    const locText = document.getElementById('location-text');
    let stream = null;

    if (startBtn) {
        startBtn.addEventListener('click', async () => {
            try {
                stream = await navigator.mediaDevices.getUserMedia({ 
                    video: { facingMode: "environment" } 
                });
                video.srcObject = stream;
                startBtn.classList.add('hidden');
                captureBtn.classList.remove('hidden');
                
                // Fetch GPS
                navigator.geolocation.getCurrentPosition(pos => {
                    const coords = `${pos.coords.latitude.toFixed(6)}, ${pos.coords.longitude.toFixed(6)}`;
                    if(locInput) locInput.value = coords;
                    if(locText) locText.innerText = `GPS Fixed: ${coords}`;
                });
            } catch (err) {
                alert("Please enable camera permissions.");
            }
        });

        captureBtn.addEventListener('click', () => {
            const canvas = document.createElement('canvas');
            canvas.width = video.videoWidth; canvas.height = video.videoHeight;
            canvas.getContext('2d').drawImage(video, 0, 0);
            photoPreview.src = canvas.toDataURL('image/jpeg');
            video.classList.add('hidden');
            photoPreview.classList.remove('hidden');
            if(stream) stream.getTracks().forEach(t => t.stop());
        });
    }
});