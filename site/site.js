// A result loads its viewer only when asked: each button becomes the viewer it names.
for (const button of document.querySelectorAll('button.launch[data-src]')) {
  button.addEventListener('click', () => {
    const frame = document.createElement('iframe');
    frame.src = button.dataset.src;
    frame.title = button.dataset.title;
    frame.allow = 'fullscreen';
    button.replaceWith(frame);
    frame.focus();
  });
}
