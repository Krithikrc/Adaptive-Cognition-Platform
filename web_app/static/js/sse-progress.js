/**
 * Server-Sent Events (SSE) Progress Handler
 * Handles real-time streaming updates for learning path generation
 */

let eventSource = null;
let progressModal = null;
let progressBar = null;
let progressMessage = null;
let cancelButton = null;

// Initialize SSE progress handler
function initSSEProgress() {
    // Create progress modal HTML
    const modalHTML = `
        <div id="progress-modal" class="fixed inset-0 bg-black bg-opacity-50 hidden items-center justify-center z-50" style="backdrop-filter: blur(8px);">
            <div class="glass-card p-10 max-w-md w-full mx-4 fade-in text-center">
                <div class="mb-8 relative">
                    <div class="w-20 h-20 border-4 border-neon-cyan border-t-transparent rounded-full animate-spin mx-auto"></div>
                    <div class="absolute inset-0 flex items-center justify-center">
                        <svg class="w-10 h-10 text-neon-cyan" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z" />
                        </svg>
                    </div>
                </div>

                <h3 class="text-2xl font-bold text-white mb-4">Preparing Your Path</h3>
                <p id="progress-message" class="text-secondary text-lg mb-6">Initializing our AI engine...</p>
                
                <p class="text-muted text-sm mb-8 italic">Focusing on your learning style for a tailored experience. This usually takes 15-30 seconds.</p>
                
                <div id="progress-bar" class="hidden"></div>
                
                <!-- Cancel Button -->
                <button id="cancel-generation" class="w-full px-4 py-3 border border-gray-600 text-gray-400 rounded-xl hover:bg-white hover:bg-opacity-5 transition-all text-sm font-medium">
                    Cancel Generation
                </button>
            </div>
        </div>
    `;
    
    // Add modal to body
    document.body.insertAdjacentHTML('beforeend', modalHTML);
    
    // Get references
    progressModal = document.getElementById('progress-modal');
    progressBar = document.getElementById('progress-bar');
    progressMessage = document.getElementById('progress-message');
    cancelButton = document.getElementById('cancel-generation');
    
    // Cancel button handler
    cancelButton.addEventListener('click', cancelGeneration);
}

// Show progress modal
function showProgressModal() {
    if (progressModal) {
        progressModal.classList.remove('hidden');
        progressModal.classList.add('flex');
        resetProgress();
    }
}

// Hide progress modal
function hideProgressModal() {
    if (progressModal) {
        progressModal.classList.add('hidden');
        progressModal.classList.remove('flex');
    }
}

// Reset progress
function resetProgress() {
    if (progressMessage) progressMessage.textContent = 'Initializing...';
}

function updateProgress(progress, message) {
    if (progressMessage) {
        progressMessage.textContent = message;
    }
}

// Show error
function showError(errorMessage) {
    if (progressMessage) {
        progressMessage.innerHTML = `<span class="text-status-error">❌ ${errorMessage}</span>`;
    }
    if (progressBar) {
        progressBar.classList.remove('bg-gradient-to-r', 'from-neon-cyan', 'to-neon-purple');
        progressBar.classList.add('bg-status-error');
    }
    
    // Change cancel button to "Close"
    if (cancelButton) {
        cancelButton.textContent = 'Close';
        cancelButton.classList.remove('border-status-error', 'text-status-error');
        cancelButton.classList.add('border-neon-cyan', 'text-neon-cyan');
    }
}

// Cancel generation
function cancelGeneration() {
    if (eventSource) {
        eventSource.close();
        eventSource = null;
    }
    hideProgressModal();
}

// Start SSE streaming
function startSSEGeneration(formData) {
    // Show progress modal
    showProgressModal();
    
    // Close any existing connection
    if (eventSource) {
        eventSource.close();
    }
    
    // Create FormData for POST request
    const urlParams = new URLSearchParams(formData);
    
    // Create EventSource with POST data (using a workaround)
    // Note: EventSource only supports GET, so we'll use fetch with streaming
    fetch('/generate-stream', {
        method: 'POST',
        body: urlParams,
        headers: {
            'Content-Type': 'application/x-www-form-urlencoded',
        }
    }).then(response => {
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        
        function readStream() {
            reader.read().then(({ done, value }) => {
                if (done) {
                    console.log('Stream complete');
                    return;
                }
                
                // Decode the chunk
                const chunk = decoder.decode(value, { stream: true });
                
                // Split by SSE message delimiter
                const messages = chunk.split('\n\n');
                
                messages.forEach(message => {
                    if (message.startsWith('data: ')) {
                        const data = message.substring(6);
                        try {
                            const parsed = JSON.parse(data);
                            handleSSEMessage(parsed);
                        } catch (e) {
                            console.error('Failed to parse SSE message:', data);
                        }
                    }
                });
                
                // Continue reading
                readStream();
            }).catch(error => {
                console.error('Stream error:', error);
                showError('Connection lost. Please try again.');
            });
        }
        
        readStream();
    }).catch(error => {
        console.error('Fetch error:', error);
        showError('Failed to start generation. Please try again.');
    });
}

// Handle SSE message
function handleSSEMessage(data) {
    console.log('SSE message:', data);
    
    // Handle error
    if (data.error) {
        showError(data.error);
        setTimeout(() => {
            hideProgressModal();
        }, 3000);
        return;
    }
    
    // Update progress
    if (data.progress !== undefined) {
        updateProgress(data.progress, data.message || '');
    }
    
    // Handle completion
    if (data.done) {
        // Add success animation
        if (progressBar) {
            progressBar.classList.add('animate-pulse');
        }
        
        // Redirect after short delay
        setTimeout(() => {
            if (data.redirect_url) {
                console.log('Redirecting to:', data.redirect_url);
                window.location.href = data.redirect_url;
            } else {
                console.error('No redirect URL provided');
                hideProgressModal();
            }
        }, 500);
    }
}

// Attach to form submission immediately since script is deferred
(function() {
    // Initialize SSE progress
    initSSEProgress();
    
    // Find the generation form
    const form = document.querySelector('form[action="/generate"]');
    
    if (form) {
        // Add checkbox for streaming mode
        const streamingCheckbox = document.createElement('div');
        streamingCheckbox.className = 'flex items-center gap-2 mt-4 hidden';
        streamingCheckbox.innerHTML = `
            <input type="checkbox" id="use-streaming" class="w-4 h-4 rounded border-neon-cyan text-neon-cyan focus:ring-neon-cyan" checked>
            <label for="use-streaming" class="text-sm text-secondary cursor-pointer">
                Enable real-time progress updates
            </label>
        `;
        
        // Insert before submit button
        const submitButton = form.querySelector('button[type="submit"]');
        if (submitButton) {
            submitButton.parentNode.insertBefore(streamingCheckbox, submitButton);
        }
        
        // Intercept form submission
        form.addEventListener('submit', function(e) {
            const useStreaming = document.getElementById('use-streaming')?.checked;
            
            if (useStreaming) {
                e.preventDefault();
                // Stop other inline form submit listeners in index.html
                e.stopImmediatePropagation();
                // Get form data
                const formData = new FormData(form);
                
                // Start SSE generation
                startSSEGeneration(formData);
            }
            // If not using streaming, let form submit normally
        });
    }
})();
