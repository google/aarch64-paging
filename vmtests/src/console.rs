// Copyright 2026 The aarch64-paging Authors.
// This project is dual-licensed under Apache 2.0 and MIT terms.
// See LICENSE-APACHE and LICENSE-MIT for details.

//! Output via the PL011 UART of QEMU's `virt` machine, and a log that is only printed if a test
//! fails.

use arm_pl011_uart::{
    DataBits, LineConfig, PL011Registers, Parity, StopBits, Uart, UniqueMmioPointer,
};
use core::fmt::{self, Write};
use core::ptr::NonNull;
use spin::mutex::SpinMutex;

/// The base address of the PL011 UART of QEMU's `virt` machine.
pub const UART_BASE: usize = 0x0900_0000;

/// The UART, once it has been enabled.
static UART: SpinMutex<Option<Uart<'static>>> = SpinMutex::new(None);

/// Enables the UART, whose baud rate etc. don't matter in QEMU.
pub fn init() {
    // SAFETY: The UART registers are identity mapped as device memory, and nothing else uses them.
    let regs =
        unsafe { UniqueMmioPointer::new(NonNull::new(UART_BASE as *mut PL011Registers).unwrap()) };
    let mut uart = Uart::new(regs);
    let config = LineConfig {
        data_bits: DataBits::Bits8,
        parity: Parity::None,
        stop_bits: StopBits::One,
    };
    uart.enable(config, 115_200, 24_000_000).unwrap();
    *UART.lock() = Some(uart);
}

/// Writes `bytes` to the UART, with a carriage return before each line feed.
fn write_bytes(bytes: impl IntoIterator<Item = u8>) {
    let mut uart = UART.lock();
    let Some(uart) = uart.as_mut() else {
        return;
    };
    let mut put = |byte| {
        while uart.is_tx_fifo_full() {}
        uart.write_word(byte);
    };
    for byte in bytes {
        if byte == b'\n' {
            put(b'\r');
        }
        put(byte);
    }
}

/// Writes formatted text to the UART.
struct Console;

impl Write for Console {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        write_bytes(s.bytes());
        Ok(())
    }
}

/// Prints a line.
pub fn print_line(line: fmt::Arguments) {
    let _ = writeln!(Console, "{line}");
}

macro_rules! println {
    ($($arg:tt)*) => {
        $crate::console::print_line(format_args!($($arg)*))
    };
}

/// Makes it possible to print from the panic handler, even if the panic occurred while printing.
pub fn unlock_for_panic() {
    if UART.is_locked() {
        // SAFETY: The program is single-threaded and runs with interrupts masked, so if the UART
        // is locked, then by the code that panicked, which will never resume.
        unsafe { UART.force_unlock() };
    }
}

/// The size of the log, which keeps the most recent output.
const LOG_SIZE: usize = 64 << 10;

/// A ring buffer with the most recent lines of the log.
struct Log {
    buffer: [u8; LOG_SIZE],
    /// The number of bytes written so far.
    written: usize,
    verbose: bool,
}

impl Write for Log {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        for c in s.bytes() {
            self.buffer[self.written % LOG_SIZE] = c;
            self.written += 1;
        }
        Ok(())
    }
}

static LOG: SpinMutex<Log> = SpinMutex::new(Log {
    buffer: [0; LOG_SIZE],
    written: 0,
    verbose: false,
});

/// Makes `log` print lines right away rather than when a test fails.
pub fn set_verbose(verbose: bool) {
    LOG.lock().verbose = verbose;
}

/// Adds a line to the log.
pub fn log(line: fmt::Arguments) {
    let mut log = LOG.lock();
    if log.verbose {
        println!("{line}");
    } else {
        let _ = writeln!(log, "{line}");
    }
}

/// Prints the most recent lines of the log, unless they have been printed already.
pub fn dump_log() {
    // The panic may have occurred while the log was locked.
    let Some(log) = LOG.try_lock() else {
        return;
    };
    if log.verbose || log.written == 0 {
        return;
    }
    let start = log.written.saturating_sub(LOG_SIZE);
    let mut bytes = (start..log.written).map(|i| log.buffer[i % LOG_SIZE]);
    if start > 0 {
        println!("[... earlier lines of the log omitted ...]");
        // Skip the rest of the oldest line, which is incomplete.
        bytes.by_ref().find(|&c| c == b'\n');
    }
    write_bytes(bytes);
}
