// Copyright 2026 The aarch64-paging Authors.
// This project is dual-licensed under Apache 2.0 and MIT terms.
// See LICENSE-APACHE and LICENSE-MIT for details.

//! Randomized tests of `aarch64-paging` with page tables that are actually live, in a bare-metal
//! virtual machine, i.e., QEMU's `virt` machine with TCG, or with KVM on an arm64 host.
//!
//! The tests run at EL1 with the EL1&0 translation regime, or at EL2 with the EL2&0 translation
//! regime, with VHE enabled, if the virtual machine starts at EL2 (`-M virt,virtualization=on`,
//! which needs nested virtualization support with KVM). See `fuzz.rs` for what they check.
//!
//! The kernel command line (`-append`) may contain these options:
//!
//! - `runs=<n>`: the number of sequences of updates per test variant;
//! - `ops=<n>`: the number of updates per sequence;
//! - `seed=<n>`: run only the sequence with this seed, which is printed before each sequence;
//! - `variant=lower|upper`: run only the variant for the lower or upper VA range;
//! - `verbose=1`: print the updates as they are made, rather than only when a test fails.

#![no_std]
#![no_main]

extern crate alloc;

#[macro_use]
mod console;
mod exceptions;
mod fuzz;

// The shared part of the randomized tests refers to the crate under test via `crate::` paths.
use aarch64_paging::{MapError, Mapping, descriptor, paging};

use aarch64_paging::descriptor::El1Attributes;
use aarch64_paging::paging::{El1And0, El2And0};
use aarch64_rt::{InitialPagetable, entry};
use arm_sysregs::el0::accessors::read_currentel;
use arm_sysregs::el1::accessors::{read_tcr_el1, write_tcr_el1};
use arm_sysregs::el1::registers::TcrEl1;
use buddy_system_allocator::LockedHeap;
use core::arch::{asm, naked_asm};
use core::panic::PanicInfo;
use dtoolkit::fdt::Fdt;
use dtoolkit::{Node, Property};
use smccc::{Hvc, Smc, psci};

/// The size of each block of the initial identity map.
const BLOCK_SIZE: usize = 1 << 30;
/// The physical address range of the devices of the `virt` machine that are used.
const DEVICES: (usize, usize) = (0, 1 << 30);
/// The physical address range of RAM, assuming that the virtual machine has 4 GiB of it.
const RAM: (usize, usize) = (1 << 30, 5 << 30);
/// The size of the heap, which follows the image.
const HEAP_SIZE: usize = 64 << 20;
/// The address at which QEMU puts the device tree for an ELF image that is loaded above it.
const FDT_ADDRESS: usize = 0x4000_0000;

/// The attributes of the identity map of the devices.
const DEVICE_ATTRIBUTES: El1Attributes = El1Attributes::VALID
    .union(El1Attributes::ATTRIBUTE_INDEX_0)
    .union(El1Attributes::ACCESSED)
    .union(El1Attributes::PXN)
    .union(El1Attributes::UXN);
/// The attributes of the identity map of RAM.
const RAM_ATTRIBUTES: El1Attributes = El1Attributes::VALID
    .union(El1Attributes::ATTRIBUTE_INDEX_1)
    .union(El1Attributes::INNER_SHAREABLE)
    .union(El1Attributes::ACCESSED);

/// MAIR: Device-nGnRE, Normal write-back cacheable, and Normal non-cacheable memory.
const MAIR: u64 = 0x04 | 0xff << 8 | 0x44 << 16;
/// TCR, apart from the IPS field, with the ASID taken from TTBR0 (A1 = 0).
const TCR: u64 = 25 // T0SZ: 39-bit VA range
    | 0b01 << 8 // IRGN0: write-back, write-allocate
    | 0b01 << 10 // ORGN0: write-back, write-allocate
    | 0b11 << 12 // SH0: inner shareable
    | 25 << 16 // T1SZ: 39-bit VA range
    | 0b01 << 24 // IRGN1: write-back, write-allocate
    | 0b01 << 26 // ORGN1: write-back, write-allocate
    | 0b11 << 28 // SH1: inner shareable
    | 0b10 << 30; // TG1: 4 KiB granule
/// SCTLR, with the bits that are RES1 in Armv8.0 set.
const SCTLR: u64 = 1 << 0 // M: MMU enabled
    | 1 << 2 // C: data caches enabled
    | 1 << 3 // SA: stack alignment checks
    | 1 << 4 // SA0
    | 1 << 11 // EOS
    | 1 << 12 // I: instruction caches enabled
    | 1 << 20 // TSCXT
    | 1 << 22 // EIS
    | 1 << 23 // SPAN: PSTATE.PAN left alone on exception entry
    | 1 << 28 // nTLSMD
    | 1 << 29; // LSMAOE
/// HCR_EL2: E2H, TGE and RW.
const HCR_EL2: u64 = 1 << 34 | 1 << 27 | 1 << 31;
const PSCI_SYSTEM_OFF: u64 = 0x8400_0008;

/// The initial identity map, which maps the devices and RAM with level 1 block descriptors, in the
/// same way as the page tables of the tests for the lower VA range do.
static IDMAP: InitialPagetable = {
    let mut table = [0; 512];
    let mut pa = DEVICES.0;
    while pa < DEVICES.1 {
        table[pa / BLOCK_SIZE] = pa | DEVICE_ATTRIBUTES.bits();
        pa += BLOCK_SIZE;
    }
    pa = RAM.0;
    while pa < RAM.1 {
        table[pa / BLOCK_SIZE] = pa | RAM_ATTRIBUTES.bits();
        pa += BLOCK_SIZE;
    }
    InitialPagetable(table)
};

/// The initial page table for TTBR1, which maps nothing.
static EMPTY: InitialPagetable = InitialPagetable([0; 512]);

// The entry point of `aarch64-rt` calls this before anything else, to enable the MMU. Unlike the
// version that its `initial_pagetable!` macro generates, it enables VHE first if the virtual
// machine starts at EL2, and it sets up TTBR1 as well, for the tests for the upper VA range. It
// preserves x0-x3, and doesn't use the stack, which hasn't been set up yet.
#[unsafe(naked)]
#[unsafe(no_mangle)]
extern "C" fn enable_mmu() {
    naked_asm!(
        r#"
        /*
         * If started at EL2, enable VHE with HCR_EL2.{{E2H, TGE}} = {{1, 1}}, so that the EL2&0
         * translation regime is used, and so that the EL1 system register names that are used from
         * here on refer to the corresponding EL2 registers.
         */
        mrs     x8, CurrentEL
        ubfx    x8, x8, #2, #2
        cmp     x8, #1
        b.eq    1f
        cmp     x8, #2
        b.ne    .Lunsupported
        mrs     x9, id_aa64mmfr1_el1
        ubfx    x9, x9, #8, #4              /* VH */
        cbz     x9, .Lunsupported
        ldr     x9, ={hcr_el2}
        msr     hcr_el2, x9
        isb
    1:  mrs     x9, id_aa64mmfr0_el1
        ubfx    x10, x9, #28, #4            /* TGran4 */
        cmp     x10, #0xf
        b.eq    .Lunsupported
        ubfx    x9, x9, #0, #4              /* PARange */
        mov     x10, #5                     /* 48 bits */
        cmp     x9, x10
        csel    x9, x9, x10, lo
        ldr     x10, ={tcr}
        bfi     x10, x9, #32, #3            /* IPS */
        msr     tcr_el1, x10
        ldr     x9, ={mair}
        msr     mair_el1, x9
        adrp    x9, {idmap}
        add     x9, x9, :lo12:{idmap}
        msr     ttbr0_el1, x9
        adrp    x9, {empty}
        add     x9, x9, :lo12:{empty}
        msr     ttbr1_el1, x9
        isb
        tlbi    vmalle1
        dsb     nsh
        isb
        ldr     x9, ={sctlr}
        msr     sctlr_el1, x9
        isb
        ret
    .Lunsupported:
        adr     x9, .Lunsupported_message
        mov     x10, #{uart}
    2:  ldrb    w11, [x9], #1
        cbz     w11, 3f
        str     w11, [x10]
        b       2b
    3:  ldr     x0, ={psci_system_off}
        cmp     x8, #1
        b.ne    4f
        hvc     #0
    4:  smc     #0
    5:  wfi
        b       5b
    .Lunsupported_message:
        .asciz  "Unsupported exception level or CPU features\r\ntest result: FAILED\r\n"
    "#,
    hcr_el2 = const HCR_EL2,
    tcr = const TCR,
    mair = const MAIR,
    sctlr = const SCTLR,
    idmap = sym IDMAP,
    empty = sym EMPTY,
    uart = const console::UART_BASE,
    psci_system_off = const PSCI_SYSTEM_OFF,
    );
}

#[global_allocator]
static HEAP: LockedHeap<32> = LockedHeap::empty();

/// Returns the current exception level.
fn current_el() -> u8 {
    read_currentel().el()
}

/// Invalidates all TLB entries of the current translation regime on this CPU.
fn flush_tlb() {
    // SAFETY: TLB invalidation has no effect on the program, other than making it use the current
    // page tables.
    unsafe {
        asm!(
            "dsb ishst",
            "tlbi vmalle1",
            "dsb nsh",
            "isb",
            options(nostack)
        )
    };
}

/// Sets or clears TCR.A1, to use the ASID of TTBR1 or TTBR0, respectively.
fn set_tcr_a1(a1: bool) {
    let mut tcr = read_tcr_el1();
    tcr.set(TcrEl1::A1, a1);
    // SAFETY: This only changes which ASID is used, and invalidates the TLB afterwards, as entries
    // may have been tagged with the other one.
    unsafe {
        write_tcr_el1(tcr);
        asm!("isb", options(nomem, nostack));
    }
    flush_tlb();
}

/// The options given on the kernel command line.
pub struct Config {
    runs: usize,
    ops: usize,
    seed: Option<u64>,
    lower: bool,
    upper: bool,
    verbose: bool,
}

impl Config {
    fn parse(bootargs: &str) -> Self {
        let mut config = Self {
            runs: 8,
            ops: 300,
            seed: None,
            lower: true,
            upper: true,
            verbose: false,
        };
        for arg in bootargs.split_ascii_whitespace() {
            let (key, value) = arg.split_once('=').unwrap_or((arg, "1"));
            let number = || {
                match value.strip_prefix("0x") {
                    Some(hex) => u64::from_str_radix(hex, 16),
                    None => value.parse(),
                }
                .unwrap_or_else(|_| panic!("invalid value for {key}: {value}"))
            };
            match key {
                "runs" => config.runs = number() as usize,
                "ops" => config.ops = number() as usize,
                "seed" => config.seed = Some(number()),
                "variant" => {
                    config.lower = value == "lower";
                    config.upper = value == "upper";
                }
                "verbose" => config.verbose = number() != 0,
                _ => println!("ignoring unknown option {arg}"),
            }
        }
        config
    }
}

/// Returns the device tree that QEMU passes, if there is one.
fn fdt() -> Option<Fdt<'static>> {
    // SAFETY: The start of RAM is identity mapped and not used by the program, and QEMU puts the
    // device tree there if it fits, which `from_raw` checks the header of first.
    unsafe { Fdt::from_raw(FDT_ADDRESS as *const u8) }.ok()
}

/// Turns the virtual machine off.
fn system_off() -> ! {
    let method = fdt()
        .and_then(|fdt| fdt.find_node("/psci"))
        .and_then(|psci| psci.property("method"))
        .and_then(|method| method.value_as::<&str>().ok());
    let smc = match method {
        Some("smc") => true,
        Some("hvc") => false,
        // QEMU uses the SMC conduit if EL2 is implemented, and the HVC one otherwise.
        _ => current_el() == 2,
    };
    // This doesn't return if it succeeds.
    let _ = if smc {
        psci::system_off::<Smc>()
    } else {
        psci::system_off::<Hvc>()
    };
    loop {
        // SAFETY: Waiting for an interrupt has no effect on the program.
        unsafe { asm!("wfi", options(nomem, nostack)) };
    }
}

entry!(main, 256);

fn main(_: u64, _: u64, _: u64, _: u64) -> ! {
    console::init();
    unsafe extern "C" {
        /// The end of the image, as defined by the linker script of `aarch64-rt`.
        static dma_region: u8;
    }
    // SAFETY: The heap is RAM that follows the image, which nothing else uses.
    unsafe {
        HEAP.lock().init(&raw const dma_region as usize, HEAP_SIZE);
    }
    let fdt = fdt().expect("No device tree found");
    let bootargs = fdt
        .chosen()
        .and_then(|chosen| chosen.bootargs().ok().flatten())
        .unwrap_or("");
    let config = Config::parse(bootargs);
    let memory = fdt
        .memory()
        .ok()
        .and_then(|memory| memory.reg().ok().flatten()?.next())
        .and_then(|reg| {
            let start = reg.address::<u64>().ok()?;
            Some((
                start as usize,
                start.checked_add(reg.size::<u64>().ok()?)? as usize,
            ))
        });
    match memory {
        Some((start, end)) if start <= RAM.0 && RAM.1 <= end => {}
        Some((start, end)) => panic!(
            "RAM must cover {:#x}..{:#x}, but it covers {start:#x}..{end:#x}",
            RAM.0, RAM.1
        ),
        None => panic!("No memory node found in the device tree"),
    }
    let el = current_el();
    let sequences = if el == 2 {
        println!("Running at EL2 with VHE, using the EL2&0 translation regime");
        fuzz::run::<El2And0>(&config)
    } else {
        println!("Running at EL1, using the EL1&0 translation regime");
        fuzz::run::<El1And0>(&config)
    };
    println!("test result: ok. {sequences} sequences passed");
    system_off()
}

#[panic_handler]
fn panic(info: &PanicInfo) -> ! {
    console::unlock_for_panic();
    console::dump_log();
    println!("{info}");
    println!("test result: FAILED");
    system_off()
}
