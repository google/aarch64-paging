// Copyright 2026 The aarch64-paging Authors.
// This project is dual-licensed under Apache 2.0 and MIT terms.
// See LICENSE-APACHE and LICENSE-MIT for details.

//! Memory accesses that report faults rather than causing a panic, by means of a synchronous
//! exception handler for the exception vector of `aarch64-rt`.

use aarch64_rt::{ExceptionHandlers, RegisterStateRef, exception_handlers};
use arm_sysregs::el1::accessors::{read_esr_el1, read_far_el1};
use core::arch::naked_asm;
use core::fmt::{self, Display, Formatter};

#[repr(C)]
struct ReadResult {
    value: u64,
    esr: u64,
}

#[unsafe(naked)]
unsafe extern "C" fn probe_read(va: usize, zero: usize) -> ReadResult {
    naked_asm!(
        r#"
        /*
         * Loads from the address in x0, and returns the value in x0, and 0 in x1, or the ESR with
         * bit 63 set in x1 if the load causes a data abort.
         */
        ldr     x0, [x0]
        ret
        "#
    );
}

#[unsafe(naked)]
unsafe extern "C" fn probe_write(va: usize, value: u64, zero: usize) -> u64 {
    naked_asm!(
        r#"
        /*
         * Stores x1 to the address in x0, and returns 0 in x0, or the ESR with bit 63 set if the
         * store causes a data abort.
         */
        str     x1, [x0]
        mov     x0, x2
        ret
        "#
    );
}

/// Set in the ESR values that are returned for faulting accesses, so that they're never 0.
const FAULTED: u64 = 1 << 63;
/// The exception class of a data abort taken without a change in exception level.
const EC_DATA_ABORT_SAME_EL: u64 = 0x25;

exception_handlers!(Exceptions);

/// Makes the probe functions return the ESR if their access causes a data abort. All other
/// exceptions cause a panic.
struct Exceptions;

impl ExceptionHandlers for Exceptions {
    extern "C" fn sync_current(mut register_state: RegisterStateRef) {
        // With VHE, these access ESR_EL2 and FAR_EL2 when running at EL2.
        let esr = read_esr_el1().bits();
        if (esr >> 26) & 0x3f == EC_DATA_ABORT_SAME_EL {
            let (read, write) = (
                probe_read as *const () as usize,
                probe_write as *const () as usize,
            );
            // The register in which the probe function returns the ESR, if it caused the abort.
            let register = match register_state.elr {
                elr if elr == read => Some(1),
                elr if elr == write => Some(2),
                _ => None,
            };
            if let Some(register) = register {
                // SAFETY: The probe function expects the ESR in this register if the access
                // causes a data abort, and the access to be skipped.
                let state = unsafe { register_state.get_mut() };
                state.registers[register] = esr | FAULTED;
                state.elr += 4;
                return;
            }
        }
        panic!(
            "Unexpected synchronous exception: ESR {esr:#x}, FAR {:#x}, ELR {:#x}",
            read_far_el1().bits(),
            register_state.elr
        );
    }
}

/// The outcome of a memory access.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fault {
    /// A translation fault.
    Translation,
    /// An access flag fault.
    AccessFlag,
    /// A permission fault.
    Permission,
    /// A TLB conflict abort.
    TlbConflict,
    /// Any other data abort, with its ESR.
    Other(u64),
}

impl Fault {
    fn from_esr(esr: u64) -> Self {
        // The data fault status code.
        match esr & 0x3f {
            0b000100..=0b000111 => Self::Translation,
            0b001000..=0b001011 => Self::AccessFlag,
            0b001100..=0b001111 => Self::Permission,
            0b110000 => Self::TlbConflict,
            _ => Self::Other(esr & !FAULTED),
        }
    }
}

impl Display for Fault {
    fn fmt(&self, f: &mut Formatter) -> fmt::Result {
        match self {
            Self::Translation => write!(f, "translation fault"),
            Self::AccessFlag => write!(f, "access flag fault"),
            Self::Permission => write!(f, "permission fault"),
            Self::TlbConflict => write!(f, "TLB conflict abort"),
            Self::Other(esr) => write!(f, "data abort with ESR {esr:#x}"),
        }
    }
}

/// Loads the 64-bit value at `va`, and returns the fault instead if the load causes a data abort.
///
/// # Safety
///
/// `va` must be 8-byte aligned, and it must not map memory that the program uses in a way that
/// breaks Rust's aliasing rules.
pub unsafe fn read(va: usize) -> Result<u64, Fault> {
    // SAFETY: The probe function loads from `va`, which our caller promises to be fine, and the
    // exception handler makes it return the fault if the load causes a data abort.
    let result = unsafe { probe_read(va, 0) };
    match result.esr {
        0 => Ok(result.value),
        esr => Err(Fault::from_esr(esr)),
    }
}

/// Stores `value` at `va`, and returns the fault instead if the store causes a data abort.
///
/// # Safety
///
/// `va` must be 8-byte aligned, and it must not map memory that the program uses in a way that
/// breaks Rust's aliasing rules.
pub unsafe fn write(va: usize, value: u64) -> Result<(), Fault> {
    // SAFETY: The probe function stores to `va`, which our caller promises to be fine, and the
    // exception handler makes it return the fault if the store causes a data abort.
    match unsafe { probe_write(va, value, 0) } {
        0 => Ok(()),
        esr => Err(Fault::from_esr(esr)),
    }
}
