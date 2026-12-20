# Build con MSYS2/MinGW (entorno UCRT64): make
CC ?= gcc
PKG_CONFIG ?= pkgconf
CFLAGS ?= -O2 -Wall -Wextra -std=c11

all: tensorlang-gui.exe

tensorlang-gui.exe: main.c copy_code.c copy_code.h
	$(CC) $(CFLAGS) -o $@ main.c copy_code.c $(shell $(PKG_CONFIG) --cflags --libs gtk4)

clean:
	rm -f tensorlang-gui.exe

.PHONY: all clean
