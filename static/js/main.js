document.addEventListener("DOMContentLoaded", () => {
    const fileInput = document.getElementById("file-upload");
    if (!fileInput) return; // Not on the recognition page

    const dropZone = document.getElementById("drop-zone");
    const previewContainer = document.getElementById("preview-container");
    const previewImage = document.getElementById("preview-image");
    const predictBtn = document.getElementById("predict-btn");
    
    const progressContainer = document.getElementById("progress-container");
    const progressBar = document.getElementById("progress-bar");
    const progressText = document.getElementById("progress-text");
    
    const resultBox = document.getElementById("result-box");
    const resultText = document.getElementById("result-text");

    let selectedFile = null;

    // Drag & Drop visual effects
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', function() {
        if (this.files && this.files[0]) {
            handleFile(this.files[0]);
        }
    });

    function handleFile(file) {
        if (!file.type.match('image.*')) {
            alert('Please select a valid image file (JPEG/PNG)');
            return;
        }
        selectedFile = file;
        const reader = new FileReader();
        reader.onload = function(e) {
            previewImage.src = e.target.result;
            previewContainer.style.display = 'block';
            resultBox.style.display = 'none'; // Hide old results
            predictBtn.style.display = 'inline-block'; // Show predict CTA
        }
        reader.readAsDataURL(file);
    }

    predictBtn.addEventListener('click', () => {
        if (!selectedFile) {
            alert('Please upload an image first.');
            return;
        }

        // Setup UI for analysis
        predictBtn.disabled = true;
        predictBtn.textContent = 'Analyzing...';
        progressContainer.style.display = 'block';
        progressText.style.display = 'block';
        resultBox.style.display = 'none';

        // Fake progress animation while waiting for fetch
        let progress = 0;
        progressText.innerText = "Calibrating Neural Network...";
        const interval = setInterval(() => {
            progress += 5;
            if (progress > 90) clearInterval(interval);
            progressBar.style.width = `${progress}%`;
            
            if (progress === 30) progressText.innerText = "Extracting Image Features...";
            if (progress === 60) progressText.innerText = "Running Classification Patterns...";
        }, 120);

        // Upload and predict
        const formData = new FormData();
        formData.append('file', selectedFile);

        fetch('/api/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => response.json())
        .then(data => {
            clearInterval(interval);
            progressBar.style.width = '100%';
            progressText.innerText = "Scan Complete!";

            // Small delay for UX perfection
            setTimeout(() => {
                progressContainer.style.display = 'none';
                progressText.style.display = 'none';
                predictBtn.disabled = false;
                predictBtn.textContent = 'Run Diagnostic Scanner';

                if (data.error) {
                    alert('Error: ' + data.error);
                } else {
                    resultBox.style.display = 'block';
                    resultBox.className = 'result-box result-success';
                    resultText.innerHTML = `<strong>${data.prediction}</strong>`;
                    
                    const solutionContainer = document.getElementById('solution-container');
                    const solutionText = document.getElementById('solution-text');
                    
                    if (data.solution) {
                        solutionContainer.style.display = 'block';
                        solutionText.textContent = data.solution;
                    } else {
                        if (solutionContainer) solutionContainer.style.display = 'none';
                    }
                    
                    if(data.is_healthy) {
                        launchConfetti();
                    }
                }
                progressBar.style.width = '0%';
            }, 800);
        })
        .catch(error => {
            console.error('Error:', error);
            clearInterval(interval);
            progressContainer.style.display = 'none';
            progressText.style.display = 'none';
            predictBtn.disabled = false;
            predictBtn.textContent = 'Run Diagnostic Scanner';
            alert('An error occurred during network request.');
        });
    });
    
    // Fun confetti physics effect for healthy plant
    function launchConfetti() {
        const canvas = document.createElement('canvas');
        canvas.style.position = 'fixed';
        canvas.style.top = '0';
        canvas.style.left = '0';
        canvas.style.width = '100vw';
        canvas.style.height = '100vh';
        canvas.style.pointerEvents = 'none';
        canvas.style.zIndex = '9999';
        document.body.appendChild(canvas);
        
        const ctx = canvas.getContext('2d');
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
        
        const particles = [];
        const colors = ['#4CAF50', '#8BC34A', '#CDDC39', '#FFEB3B'];
        
        for(let i=0; i<150; i++) {
            particles.push({
                x: canvas.width / 2,
                y: canvas.height + 10,
                vx: (Math.random() - 0.5) * 20,
                vy: (Math.random() - 1) * 25 - 5,
                size: Math.random() * 8 + 4,
                color: colors[Math.floor(Math.random() * colors.length)],
                life: 1
            });
        }
        
        function animate() {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            let active = false;
            particles.forEach(p => {
                if(p.life > 0) {
                    active = true;
                    p.x += p.vx;
                    p.y += p.vy;
                    p.vy += 0.4;
                    p.life -= 0.008;
                    
                    ctx.globalAlpha = p.life < 0 ? 0 : p.life;
                    ctx.fillStyle = p.color;
                    ctx.fillRect(p.x, p.y, p.size, p.size);
                }
            });
            if(active) requestAnimationFrame(animate);
            else document.body.removeChild(canvas);
        }
        animate();
    }
});
