  .section .rodata
  .global g_model
  .global g_model_len
  .balign 16
g_model:
  .incbin MODEL_PATH
g_model_end:
  .balign 4
g_model_len:
  .long g_model_end - g_model
  .section .note.GNU-stack,"",@progbits
