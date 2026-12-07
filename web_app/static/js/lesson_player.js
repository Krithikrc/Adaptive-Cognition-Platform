/**
 * Lesson Player Utility
 * Handles on-demand AI lesson generation and display in chat style.
 */

const LessonPlayer = {
    modal: null,
    contentBox: null,
    topicTitle: null,
    
    init() {
        // Create modal if it doesn't exist
        if (!document.getElementById('lesson-modal')) {
            this.createModal();
        }
        
        this.modal = document.getElementById('lesson-modal');
        this.contentBox = document.getElementById('lesson-modal-content');
        this.topicTitle = document.getElementById('lesson-modal-title');
        
        // Listen for close button
        document.getElementById('lesson-modal-close').addEventListener('click', () => {
            this.modal.classList.add('hidden');
        });
        
        // Listen for global quick-learn buttons
        document.addEventListener('click', (e) => {
            const btn = e.target.closest('.quick-learn-btn');
            if (btn) {
                const topic = btn.dataset.topic;
                const mainTopic = btn.dataset.mainTopic || '';
                const style = document.getElementById('learning_style')?.value || 'visual';
                this.startLesson(topic, style, mainTopic);
            }
        });

        // Listen for lesson chat form
        document.addEventListener('submit', async (e) => {
            if (e.target.id === 'lesson-chat-form') {
                e.preventDefault();
                const input = document.getElementById('lesson-chat-input');
                const question = input.value.trim();
                const currentTopic = this.topicTitle.innerText.split('Learning ')[1]?.split(' (')[0] || '';
                
                if (!question) return;
                
                // Add user message to UI
                this.appendChatBubble('user', question);
                input.value = '';
                
                // Add thinking bubble
                const thinkingId = 'thinking-' + Date.now();
                const thinkingHtml = `
                    <div id="${thinkingId}" class="flex items-start gap-3 mb-6 animate-pulse">
                        <div class="w-8 h-8 rounded-full bg-gray-700 flex-shrink-0"></div>
                        <div class="bg-gray-800/50 p-4 rounded-2xl rounded-tl-none w-1/2">
                            <div class="h-3 bg-gray-700 rounded w-full mb-2"></div>
                            <div class="h-3 bg-gray-700 rounded w-5/6"></div>
                        </div>
                    </div>
                `;
                this.contentBox.insertAdjacentHTML('beforeend', thinkingHtml);
                this.contentBox.scrollTop = this.contentBox.scrollHeight;

                try {
                    const response = await fetch('/api/ask', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({
                            question: question,
                            topic: currentTopic, // Help the backend context
                            path_id: window.pathId || ''
                        })
                    });
                    
                    const data = await response.json();
                    document.getElementById(thinkingId)?.remove();
                    
                    if (data.success) {
                        const answer = data.reply || (data.data && data.data.answer) || data.answer || "I couldn't generate an answer.";
                        this.appendChatBubble('ai', answer);
                    } else {
                        const errorMsg = data.message || data.error || "Failed to get response.";
                        this.appendChatBubble('ai', "Error: " + errorMsg);
                    }
                } catch (error) {
                    document.getElementById(thinkingId)?.remove();
                    this.appendChatBubble('ai', "Failed to connect to AI server.");
                }
            }
        });
    },
    
    createModal() {
        const modalHtml = `
            <div id="lesson-modal" class="hidden fixed inset-0 z-[100] flex items-center justify-center p-4 bg-black/80 backdrop-blur-md">
                <div class="bg-gray-900 border border-gray-800 rounded-3xl w-full max-w-4xl max-h-[90vh] flex flex-col shadow-2xl overflow-hidden">
                    <div class="p-6 border-b border-gray-800 flex justify-between items-center bg-gray-900/50">
                        <div class="flex items-center gap-3">
                            <div class="w-10 h-10 rounded-full bg-neon-cyan flex items-center justify-center text-black font-bold">AI</div>
                            <div>
                                <h3 id="lesson-modal-title" class="text-xl font-bold text-white">Generating Lesson...</h3>
                                <p class="text-xs text-neon-cyan">Interactive Chat Session</p>
                            </div>
                        </div>
                        <button id="lesson-modal-close" class="text-gray-400 hover:text-white p-2">
                            <svg class="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M6 18L18 6M6 6l12 12"></path></svg>
                        </button>
                    </div>
                    <div id="lesson-modal-content" class="flex-1 overflow-y-auto p-8 space-y-6 scrollbar-thin scrollbar-thumb-gray-800">
                        <!-- Chat bubbles will go here -->
                        <div class="flex items-center justify-center h-64">
                            <div class="animate-spin rounded-full h-12 w-12 border-b-2 border-neon-cyan"></div>
                        </div>
                    </div>
                    <div class="p-4 border-t border-gray-800 bg-gray-900/80">
                        <form id="lesson-chat-form" class="flex gap-2">
                            <input type="text" id="lesson-chat-input" placeholder="Ask a follow-up question about this lesson..." 
                                class="flex-1 bg-gray-800 border border-gray-700 rounded-xl px-4 py-3 text-sm text-white focus:outline-none focus:border-neon-cyan transition-colors">
                            <button type="submit" class="bg-neon-cyan hover:bg-opacity-80 text-black font-bold px-6 py-2 rounded-xl transition-all flex items-center gap-2">
                                <span>Send</span>
                                <svg class="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 5l7 7-7 7M5 5l7 7-7 7"></path></svg>
                            </button>
                        </form>
                    </div>
                </div>
            </div>
        `;
        document.body.insertAdjacentHTML('beforeend', modalHtml);
    },
    
    async startLesson(topic, learningStyle, mainTopic = '') {
        this.modal.classList.remove('hidden');
        this.topicTitle.innerText = mainTopic ? `Learning ${topic} (${mainTopic})` : `Learning ${topic}`;
        this.contentBox.innerHTML = `
            <div class="flex items-start gap-4 animate-pulse">
                <div class="w-8 h-8 rounded-full bg-gray-700"></div>
                <div class="bg-gray-800 p-4 rounded-2xl rounded-tl-none w-2/3">
                    <div class="h-4 bg-gray-700 rounded w-full mb-2"></div>
                    <div class="h-4 bg-gray-700 rounded w-5/6"></div>
                </div>
            </div>
        `;
        
        try {
            const response = await fetch('/api/lesson', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    topic: topic, 
                    main_topic: mainTopic,
                    learning_style: learningStyle 
                })
            });
            
            const data = await response.json();
            if (data.success) {
                this.renderLesson(data.lesson, topic);
            } else {
                this.contentBox.innerHTML = `<p class="text-red-500">Error: ${data.error}</p>`;
            }
        } catch (error) {
            this.contentBox.innerHTML = `<p class="text-red-500">Failed to connect to AI server.</p>`;
        }
    },
    
    renderLesson(lesson, fallbackTopic = "this topic") {
        this.contentBox.innerHTML = '';
        if (!lesson) {
            this.appendChatBubble('ai', "I apologize, but I couldn't generate the lesson content right now. Please try again.");
            return;
        }
        
        // Intro message
        const title = (lesson && lesson.title) ? lesson.title : fallbackTopic;
        const description = (lesson && lesson.description) ? lesson.description : `Welcome! Let's explore ${title}.`;
        this.appendChatBubble('ai', description);
        
        // Sections
        if (lesson.sections) {
            lesson.sections.forEach((section, idx) => {
                setTimeout(() => {
                    let content = `### ${section.title}\n\n${section.content}`;
                    if (section.examples && section.examples.length > 0) {
                        content += `\n\n**Examples:**\n` + section.examples.map(ex => `- ${ex}`).join('\n');
                    }
                    this.appendChatBubble('ai', content);
                }, idx * 1000); // Stagger bubbles for "live" feel
            });
        }
    },
    
    appendChatBubble(role, content) {
        const bubble = document.createElement('div');
        bubble.className = `flex ${role === 'user' ? 'justify-end' : 'justify-start'} mb-6`;
        
        const inner = `
            <div class="flex items-start gap-3 max-w-[90%]">
                ${role === 'ai' ? '<div class="w-8 h-8 rounded-full bg-neon-purple flex-shrink-0 flex items-center justify-center text-[10px] font-bold">AI</div>' : ''}
                <div class="${role === 'ai' ? 'bg-gray-800/80 border border-gray-700' : 'bg-neon-purple/20 border border-neon-purple/30'} p-5 rounded-2xl ${role === 'ai' ? 'rounded-tl-none' : 'rounded-tr-none'} shadow-sm">
                    <div class="markdown-content prose prose-invert prose-sm max-w-none text-gray-200">
                        ${marked.parse(content)}
                    </div>
                </div>
            </div>
        `;
        bubble.innerHTML = inner;
        this.contentBox.appendChild(bubble);
        this.contentBox.scrollTop = this.contentBox.scrollHeight;
        
        // Run mermaid if needed (if marked didn't handle it)
        if (content.includes('```mermaid') && typeof mermaid !== 'undefined') {
            mermaid.init(undefined, bubble.querySelectorAll('.mermaid'));
        }
    }
};

// Auto-init
document.addEventListener('DOMContentLoaded', () => LessonPlayer.init());
