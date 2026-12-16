// Copyright 2022 The aarch64-paging Authors.
// This project is dual-licensed under Apache 2.0 and MIT terms.
// See LICENSE-APACHE and LICENSE-MIT for details.

//! A library to manipulate AArch64 VMSA page tables.
//!
//! Currently it supports:
//!   - stage 1 and stage 2 page tables
//!   - 4 KiB pages
//!   - EL3, NS-EL2, NS-EL2&0 and NS-EL1&0 translation regimes
//!   - 64-bit descriptors
//!
//! Full support is provided for identity mapping ([`IdMap`](idmap::IdMap)) and linear mapping
//! ([`LinearMap`](linearmap::LinearMap)). If you want to use a different mapping scheme, you must
//! provide an implementation of the [`Translation`] trait and then use [`Mapping`] directly.
//!
//! # Example
//!
//! ```no_run
//! # #[cfg(feature = "alloc")] {
//! use aarch64_paging::{
//!     Mapping,
//!     descriptor::El1Attributes,
//!     idmap::IdTranslation,
//!     paging::{Constraints, El1And0, MemoryRegion},
//! };
//!
//! const ASID: usize = 1;
//! const ROOT_LEVEL: usize = 1;
//! const NORMAL_CACHEABLE: El1Attributes = El1Attributes::ATTRIBUTE_INDEX_1.union(El1Attributes::INNER_SHAREABLE);
//!
//! // Create a new EL1 page table with identity mapping, which implies the lower VA range.
//! let mut idmap = Mapping::new(IdTranslation::new(), ROOT_LEVEL, El1And0::with_asid(ASID));
//! // Map a 2 MiB region of memory as read-write.
//! idmap.map_fixed_range(
//!     &MemoryRegion::new(0x80200000, 0x80400000),
//!     NORMAL_CACHEABLE | El1Attributes::NON_GLOBAL | El1Attributes::VALID | El1Attributes::ACCESSED,
//!     Constraints::empty(),
//! ).unwrap();
//! // SAFETY: Everything the program uses is within the 2 MiB region mapped above.
//! unsafe {
//!     // Set `TTBR0_EL1` to activate the page table.
//!     idmap.activate();
//! }
//! # }
//! ```

#![no_std]
#![deny(clippy::undocumented_unsafe_blocks)]
#![deny(unsafe_op_in_unsafe_fn)]
#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod descriptor;
#[cfg(all(test, feature = "alloc"))]
mod fuzz;
#[cfg(feature = "alloc")]
pub mod idmap;
#[cfg(feature = "alloc")]
pub mod linearmap;
pub mod mair;
pub mod paging;
#[cfg(feature = "alloc")]
pub mod target;
#[cfg(test)]
mod tlb;

#[cfg(any(test, feature = "alloc"))]
extern crate alloc;
#[cfg(test)]
extern crate std;

use bitflags::Flags;
#[cfg(target_arch = "aarch64")]
use core::arch::asm;
#[cfg(not(feature = "portable-atomic"))]
pub(crate) use core::sync::atomic::{AtomicUsize, Ordering};
use descriptor::{
    Descriptor, DescriptorBits, PagingAttributes, PhysicalAddress, UpdatableDescriptor,
    VirtualAddress,
};
use paging::{
    Constraints, FixedTranslation, MemoryRegion, PAGE_SIZE, RootTable, Translation,
    TranslationRegime,
};
#[cfg(feature = "portable-atomic")]
pub(crate) use portable_atomic::{AtomicUsize, Ordering};
use thiserror::Error;

/// An error attempting to map some range in the page table.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum MapError {
    /// The address requested to be mapped was out of the range supported by the page table
    /// configuration.
    #[error("Virtual address {0} out of range")]
    AddressRange(VirtualAddress),
    /// The address requested to be mapped was not valid for the mapping in use.
    #[error("Invalid virtual address {0} for mapping")]
    InvalidVirtualAddress(VirtualAddress),
    /// The end of the memory region is before the start.
    #[error("End of memory region {0} is before start.")]
    RegionBackwards(MemoryRegion),
    /// There was an error while updating a page table entry.
    #[error("Error updating page table entry {0:?}")]
    PteUpdateFault(DescriptorBits),
    /// The requested flags are not supported for this mapping
    #[error("Flags {0:#x} unsupported for mapping.")]
    InvalidFlags(usize),
    /// Updating the range violates break-before-make rules and the mapping is live
    #[error("Cannot remap region {0} while translation is live.")]
    BreakBeforeMakeViolation(MemoryRegion),
}

/// Manages a level 1 page table and associated state.
///
/// Mappings should be added with [`map_range`](Self::map_range) before calling
/// [`activate`](Self::activate) to start using the new page table. To make changes which may
/// require break-before-make semantics you must first call [`deactivate`](Self::deactivate) to
/// switch back to a previous static page table, and then `activate` again after making the desired
/// changes.
#[derive(Debug)]
pub struct Mapping<T: Translation<R::Attributes>, R: TranslationRegime> {
    root: RootTable<R, T>,
    asid: R::Asid,
    active_count: AtomicUsize,
}

/// Issues an inner-shareable data synchronization barrier (DSB), which waits for all memory
/// accesses and maintenance instructions, including TLB maintenance, that precede it in program
/// order to complete.
fn dsb_ish() {
    // SAFETY: Barriers have no side effects that are observeable by the program
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!("dsb ish", options(preserves_flags, nostack));
    }
    #[cfg(test)]
    tlb::dsb(tlb::Dsb::Full);
}

/// Issues an inner-shareable data synchronization barrier (DSB) with store scope, which waits for
/// all stores that precede it in program order to complete, but not for TLB maintenance.
fn dsb_ishst() {
    // SAFETY: Barriers have no side effects that are observeable by the program
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!("dsb ishst", options(preserves_flags, nostack));
    }
    #[cfg(test)]
    tlb::dsb(tlb::Dsb::Store);
}

/// Issues a non-shareable data synchronization barrier (DSB), which waits for all memory accesses
/// and maintenance instructions that precede it in program order to complete, as far as they apply
/// to the current CPU, such as non-shareable TLB maintenance.
fn dsb_nsh() {
    // SAFETY: Barriers have no side effects that are observeable by the program
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!("dsb nsh", options(preserves_flags, nostack));
    }
    #[cfg(test)]
    tlb::dsb(tlb::Dsb::Full);
}

/// Issues an instruction synchronization barrier (ISB), so that the effects of preceding context
/// synchronization events, such as completed TLB maintenance, are visible to subsequent
/// instructions.
fn isb() {
    // SAFETY: Barriers have no side effects that are observeable by the program
    #[cfg(target_arch = "aarch64")]
    unsafe {
        asm!("isb", options(preserves_flags, nostack));
    }
}

/// Issues an inner-shareable data synchronization barrier (DSB) followed by an instruction
/// synchronization barrier (ISB) so that execution does not proceed until all TLB maintenance is
/// completed.
fn wait_for_tlb_maintenance() {
    dsb_ish();
    isb();
}

/// Issues a non-shareable data synchronization barrier (DSB) followed by an instruction
/// synchronization barrier (ISB) so that execution does not proceed until all TLB maintenance that
/// only applies to the current CPU is completed.
fn wait_for_local_tlb_maintenance() {
    dsb_nsh();
    isb();
}

/// Issues an inner-shareable data synchronization barrier (DSB) with store scope so that subsequent
/// TLB invalidation is guaranteed to purge all TLB entries that were derived from the old values of
/// descriptors that were recently modified. No ISB is needed in this case.
fn wait_for_store_completion() {
    dsb_ishst();
}

impl<T: Translation<R::Attributes>, R: TranslationRegime> Mapping<T, R> {
    /// Creates a new page table with the given translation, root level and translation regime.
    ///
    /// For translation regimes that support ASIDs, the ASID that the page table is tagged with is
    /// taken from `regime`, e.g. [`El1And0::with_asid`](paging::El1And0::with_asid). The VA range
    /// that the page table covers, i.e. which TTBR it is used with, is taken from `translation`,
    /// see [`Translation::va_range`].
    ///
    /// # Panics
    ///
    /// Panics if the root level is greater than 3, or if `translation` selects the upper VA range
    /// but `regime` only has the lower VA range.
    pub fn new(translation: T, rootlevel: usize, regime: R) -> Self {
        Self {
            asid: regime.asid(),
            root: RootTable::new(translation, rootlevel, regime),
            active_count: AtomicUsize::new(0),
        }
    }

    /// Returns a reference to the translation used for this page table.
    pub fn translation(&self) -> &T {
        self.root.translation()
    }

    /// Returns whether this mapping is currently active.
    pub fn active(&self) -> bool {
        self.active_count.load(Ordering::Acquire) != 0
    }

    /// Returns the size in bytes of the virtual address space which can be mapped in this page
    /// table.
    ///
    /// This is a function of the chosen root level.
    pub fn size(&self) -> usize {
        self.root.size()
    }

    /// Activates the page table by programming the physical address of the root page table into
    /// `TTBRn_ELx`, along with the provided ASID. The previous value of `TTBRn_ELx` is returned so
    /// that it may later be restored by passing it to [`deactivate`](Self::deactivate).
    ///
    /// In test builds or builds that do not target aarch64, the `TTBRn_ELx` access is omitted.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the page table doesn't unmap any memory which the program is
    /// using, or introduce aliases which break Rust's aliasing rules. The page table must not be
    /// dropped while it is still active on any CPU.
    pub unsafe fn activate(&self) -> usize {
        #[allow(unused_mut, unused_assignments)]
        let mut previous_ttbr = usize::MAX;

        // Mark the page tables as active before actually activating them, to avoid a race
        // condition where a CPU observing the counter at zero might assume that the page tables
        // are not active yet, while they have already been loaded into the TTBR of another CPU.
        self.mark_active();

        // Ensure that all page table updates, as well as the increment of the active counter,
        // are visible to all observers before proceeding
        dsb_ishst();
        isb();

        // SAFETY: We trust that self.root_address() returns a valid physical address of a page
        // table, and the `Drop` implementation will reset `TTBRn_ELx` before it becomes invalid.
        unsafe {
            previous_ttbr =
                R::activate(self.root_address(), self.asid, self.root.va_range_or_unit());
        }
        previous_ttbr
    }

    /// Deactivates the page table, by setting `TTBRn_ELx` to the provided value, and invalidating
    /// the TLB entries that the page table may have given rise to on the current CPU. For the EL1&0
    /// and EL2&0 translation regimes, this invalidates all TLB entries of the translation regime
    /// rather than just those for this page table's configured ASID, as those for global mappings
    /// are not tagged with an ASID. The provided TTBR value should be the value returned by the
    /// preceding [`activate`](Self::activate) call.
    ///
    /// # Safety
    ///
    /// The caller must ensure that the previous page table which this is switching back to doesn't
    /// unmap any memory which the program is using.
    pub unsafe fn deactivate(&self, #[allow(unused)] previous_ttbr: usize) {
        assert!(self.active());

        // SAFETY: This just restores the previously saved value of `TTBRn_ELx`, which must have
        // been valid.
        unsafe {
            R::deactivate(previous_ttbr, self.asid, self.root.va_range_or_unit());
        }
        self.mark_inactive();
    }

    /// Checks whether the given range can be mapped or updated while the translation is live,
    /// without violating architectural break-before-make (BBM) requirements.
    fn check_range_bbm<F>(&self, range: &MemoryRegion, updater: &F) -> Result<(), MapError>
    where
        F: Fn(&MemoryRegion, &mut UpdatableDescriptor<R::Attributes>) -> Result<(), ()> + ?Sized,
    {
        self.root.visit_range(
            range,
            &mut |mr: &MemoryRegion, d: &Descriptor<R::Attributes>, level: usize| {
                let err = MapError::BreakBeforeMakeViolation(mr.clone());
                let mut desc = UpdatableDescriptor::clone_from(d, level, true);

                updater(mr, &mut desc)
                    .and_then(|_| {
                        // A block mapping that is only partially covered by the range is split if
                        // it is modified.
                        if d.is_valid() && !mr.is_block(level) && desc.updated() {
                            // Cannot split a live block mapping
                            Err(())
                        } else {
                            Ok(())
                        }
                    })
                    .or(Err(err))
            },
        )
    }

    /// Invalidates `range` in the TLBs, so that permission changes are guaranteed to have taken
    /// effect by the time the function returns
    fn invalidate_range(&self, range: &MemoryRegion) {
        if self.active() {
            wait_for_store_completion();

            // If the mapping is active, invalidate each leaf now covering the range. A block mapping
            // of any size is removed from the TLBs by a single TLBI for any address inside it, so
            // there is no need to iterate at page granularity. Subtables removed by the update were
            // already invalidated before they were freed (see `PageTableWithLevel::free_detached`).
            // If the mapping is not active, it was either never activated, or has previously been
            // deactivated, at which point TLB invalidation would have occurred, and so no TLB
            // maintenance is needed.
            self.root
                .visit_range(
                    range,
                    &mut |mr: &MemoryRegion, _: &Descriptor<R::Attributes>, _: usize| {
                        R::invalidate_va(mr.start());
                        Ok(())
                    },
                )
                .unwrap();

            R::complete_tlb_maintenance();
        }
    }

    /// Maps the given range of virtual addresses to the corresponding range of physical addresses
    /// starting at `pa`, with the given flags, taking the given constraints into account. Like the
    /// range, `pa` is rounded down to a multiple of [`PAGE_SIZE`](paging::PAGE_SIZE), so the start
    /// of the range is mapped to the start of the page that contains `pa`.
    ///
    /// To unmap a range, pass `flags` which don't contain the [`PagingAttributes::VALID`] bit.
    /// In this case the `pa` is ignored.
    ///
    /// This should generally only be called while the page table is not active. In particular, any
    /// change that may require break-before-make per the architecture must be made while the page
    /// table is inactive. Mapping a previously unmapped memory range may be done while the page
    /// table is active. This function writes block and page entries, but only maps them if `flags`
    /// contains [`PagingAttributes::VALID`], otherwise the entries remain invalid.
    ///
    /// # Errors
    ///
    /// Returns [`MapError::RegionBackwards`] if the range is backwards.
    ///
    /// Returns [`MapError::AddressRange`] if the largest address in the `range` is greater than the
    /// largest virtual address covered by the page table given its root level.
    ///
    /// Returns [`MapError::InvalidFlags`] if the `flags` argument has unsupported attributes set.
    ///
    /// Returns [`MapError::BreakBeforeMakeViolation`] if the range intersects with live mappings,
    /// and modifying those would violate architectural break-before-make (BBM) requirements.
    pub fn map_range(
        &mut self,
        range: &MemoryRegion,
        pa: PhysicalAddress,
        flags: R::Attributes,
        constraints: Constraints,
    ) -> Result<(), MapError> {
        // Round down `pa` like `RootTable` does, so that the check for break-before-make violations
        // below agrees with it.
        let pa = pa.align_down(PAGE_SIZE);
        let live = self.active();
        if live {
            let c = |mr: &MemoryRegion, d: &mut UpdatableDescriptor<R::Attributes>| {
                let level = d.level();
                let valid = d.flags().contains(R::Attributes::VALID);
                // The output address that the start of the block or page that maps `mr` would
                // have if the update were applied to all of it, rather than just to `mr`.
                let offset = mr.start().0 % paging::granularity_at_level(level);
                let Some(pa) = (mr.start() - range.start() + pa.0).checked_sub(offset) else {
                    // The update can only be applied by splitting the block mapping, which is
                    // not permitted while it is valid. If it is invalid, none of the remaining
                    // checks are required, and we can return success right away.
                    return if valid { Err(()) } else { Ok(()) };
                };
                let flags = if level == 3 {
                    flags | R::Attributes::TABLE_OR_PAGE
                } else {
                    flags
                };
                d.set(PhysicalAddress(pa), flags)?;
                // map_range() also splits a valid block mapping that it modifies if block mappings
                // are not permitted, as well as one that it maps to an output address that isn't
                // suitably aligned for a block mapping.
                if valid
                    && level < 3
                    && flags.contains(R::Attributes::VALID)
                    && (d.updated() && constraints.contains(Constraints::NO_BLOCK_MAPPINGS)
                        || !paging::is_aligned(pa, paging::granularity_at_level(level)))
                {
                    return Err(());
                }
                Ok(())
            };
            // map_range() only splits a block mapping if its output address or attributes change.
            self.check_range_bbm(range, &c)?;
        }
        self.root.map_range(range, pa, flags, constraints, live)?;
        self.invalidate_range(range);
        Ok(())
    }

    /// Applies the provided updater function to a number of PTEs corresponding to a given memory range.
    ///
    /// This may involve splitting block entries if the provided range is not currently mapped
    /// down to its precise boundaries and the updater function modifies them. For visiting all the
    /// descriptors covering a memory range without potential splitting (and no descriptor
    /// updates), use [`walk_range`](Self::walk_range) instead.
    ///
    /// The updater function receives the following arguments:
    ///
    /// - The virtual address range mapped by each page table descriptor. A new descriptor will
    ///   have been allocated before the invocation of the updater function if a page table split
    ///   was needed.
    /// - An `UpdatableDescriptor`, which includes a mutable reference to the page table descriptor
    ///   that permits modifications and the level of a translation table the descriptor belongs to.
    ///
    /// The updater function should return:
    ///
    /// - `Ok` to continue updating the remaining entries.
    /// - `Err` to signal an error and stop updating the remaining entries.
    ///
    /// The updater function may also be called with copies of descriptors, to find out what it
    /// would do without applying the result. While the page table is active, this happens for all
    /// descriptors covering the range, to check for break-before-make violations first. It also
    /// happens for block entries that are only partially covered by the range, together with the
    /// part of the range that they cover, as such a block entry is only split if the updater
    /// function modifies its copy. So the updater function should modify such a copy if it would
    /// modify any of the descriptors that the block entry would be split into. Returning `Err` for
    /// such a copy stops the update, just like for any other descriptor.
    ///
    /// This should generally only be called while the page table is not active. In particular, any
    /// change that may require break-before-make per the architecture must be made while the page
    /// table is inactive. Mapping a previously unmapped memory range may be done while the page
    /// table is active.
    ///
    /// # Errors
    ///
    /// Returns [`MapError::PteUpdateFault`] if the updater function returns an error.
    ///
    /// Returns [`MapError::RegionBackwards`] if the range is backwards.
    ///
    /// Returns [`MapError::AddressRange`] if the largest address in the `range` is greater than the
    /// largest virtual address covered by the page table given its root level.
    ///
    /// Returns [`MapError::BreakBeforeMakeViolation`] if the range intersects with live mappings,
    /// and modifying those would violate architectural break-before-make (BBM) requirements.
    pub fn modify_range<F>(&mut self, range: &MemoryRegion, f: &F) -> Result<(), MapError>
    where
        F: Fn(&MemoryRegion, &mut UpdatableDescriptor<R::Attributes>) -> Result<(), ()> + ?Sized,
    {
        if self.active() {
            self.check_range_bbm(range, f)?;
        }

        let result = self.root.modify_range(range, f, self.active());
        // modify_range() might fail halfway if the updater function returns an error. Complete the
        // TLB maintenance for the live descriptors that it updated before that as well, as the TLB
        // might otherwise keep stale translations for them indefinitely.
        if matches!(result, Ok(true) | Err(MapError::PteUpdateFault(_))) && self.active() {
            R::complete_tlb_maintenance();
        }
        result.map(|_| ())
    }

    /// Applies the provided function to a number of PTEs corresponding to a given memory range.
    ///
    /// The virtual address range passed to the callback function may be expanded compared to the
    /// `range` parameter, due to alignment to block boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`MapError::PteUpdateFault`] if the callback function returns an error.
    ///
    /// Returns [`MapError::RegionBackwards`] if the range is backwards.
    ///
    /// Returns [`MapError::AddressRange`] if the largest address in the `range` is greater than the
    /// largest virtual address covered by the page table given its root level.
    pub fn walk_range<F>(&self, range: &MemoryRegion, f: &mut F) -> Result<(), MapError>
    where
        F: FnMut(&MemoryRegion, &Descriptor<R::Attributes>, usize) -> Result<(), ()>,
    {
        self.root.walk_range(range, f)
    }

    /// Looks for subtables whose entries are all empty and replaces them with a single empty entry,
    /// freeing the subtable.
    ///
    /// This requires walking the whole hierarchy of pagetables, so you may not want to call it
    /// every time a region is unmapped. You could instead call it when the system is under memory
    /// pressure.
    pub fn compact_subtables(&mut self) {
        self.root.compact_subtables(self.active());
    }

    /// Returns the physical address of the root table.
    ///
    /// This may be used to activate the page table by setting the appropriate TTBRn_ELx if you wish
    /// to do so yourself rather than by calling [`activate`](Self::activate). Make sure to call
    /// [`mark_active`](Self::mark_active) after doing so.
    pub fn root_address(&self) -> PhysicalAddress {
        self.root.to_physical()
    }

    /// Returns the ASID of the page table.
    pub fn asid(&self) -> R::Asid {
        self.asid
    }

    /// Marks the page table as active.
    ///
    /// This should be called if the page table is manually activated by calling
    /// [`root_address`](Self::root_address) and setting some TTBR with it. This will cause
    /// [`map_range`](Self::map_range) and [`modify_range`](Self::modify_range) to perform extra
    /// checks to avoid violating break-before-make requirements.
    ///
    /// It is called automatically by [`activate`](Self::activate).
    pub fn mark_active(&self) {
        self.active_count.fetch_add(1, Ordering::Release);
    }

    /// Marks the page table as inactive.
    ///
    /// This may be called after manually disabling the use of the page table, such as by setting
    /// the relevant TTBR to a different address.
    ///
    /// It is called automatically by [`deactivate`](Self::deactivate).
    pub fn mark_inactive(&self) {
        let l = self.active_count.fetch_sub(1, Ordering::Release);
        if l == 0 {
            // If the old value was 0, the new value underflowed
            panic!("Underflow in active count.");
        }
    }
}

impl<T: Translation<R::Attributes> + FixedTranslation, R: TranslationRegime> Mapping<T, R> {
    /// Maps the given range of virtual addresses to the corresponding physical addresses with the
    /// given flags, taking the given constraints into account.
    ///
    /// This should generally only be called while the page table is not active. In particular, any
    /// change that may require break-before-make per the architecture must be made while the page
    /// table is inactive. Mapping a previously unmapped memory range may be done while the page
    /// table is active. This function writes block and page entries, but only maps them if `flags`
    /// contains [`PagingAttributes::VALID`], otherwise the entries remain invalid.
    ///
    /// # Errors
    ///
    /// Returns [`MapError::InvalidVirtualAddress`] if the `range` is not allowed by
    /// [`FixedTranslation::virtual_to_physical`].
    ///
    /// Returns [`MapError::RegionBackwards`] if the range is backwards.
    ///
    /// Returns [`MapError::AddressRange`] if the largest address in the `range` is greater than the
    /// largest virtual address covered by the page table given its root level.
    ///
    /// Returns [`MapError::InvalidFlags`] if the `flags` argument has unsupported attributes set.
    ///
    /// Returns [`MapError::BreakBeforeMakeViolation`] if the range intersects with live mappings,
    /// and modifying those would violate architectural break-before-make (BBM) requirements.
    pub fn map_fixed_range(
        &mut self,
        range: &MemoryRegion,
        flags: R::Attributes,
        constraints: Constraints,
    ) -> Result<(), MapError> {
        let pa = self.translation().virtual_to_physical(range.start())?;
        self.map_range(range, pa, flags, constraints)
    }
}

impl<T: Translation<R::Attributes>, R: TranslationRegime> Drop for Mapping<T, R> {
    fn drop(&mut self) {
        if self.active() {
            panic!("Dropping active page table mapping!");
        }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::descriptor::{El1Attributes, El23Attributes};
    use crate::idmap::IdTranslation;
    use crate::linearmap::LinearTranslation;
    use crate::paging::{El1And0, El2, El2And0, PAGE_SIZE, VaRange};
    use alloc::vec::Vec;

    const BLOCK_SIZE: usize = PAGE_SIZE << 9;
    const NORMAL: El1Attributes = El1Attributes::VALID
        .union(El1Attributes::ACCESSED)
        .union(El1Attributes::ATTRIBUTE_INDEX_1)
        .union(El1Attributes::INNER_SHAREABLE);

    /// Maps a block at `BLOCK_SIZE`, makes it live, and then calls `map_range` with the given
    /// arguments, which must not split the live block mapping, and returns its result.
    fn try_remap_live_block(
        range: MemoryRegion,
        pa: usize,
        flags: El1Attributes,
        constraints: Constraints,
    ) -> Result<(), MapError> {
        let mut mapping = Mapping::new(IdTranslation::new(), 1, El1And0::with_asid(1));
        let block = MemoryRegion::new(BLOCK_SIZE, 2 * BLOCK_SIZE);
        mapping
            .map_range(
                &block,
                PhysicalAddress(BLOCK_SIZE),
                NORMAL,
                Constraints::empty(),
            )
            .unwrap();
        // SAFETY: This doesn't actually activate the page table in tests, it just treats it as
        // active for the sake of BBM rules.
        let ttbr = unsafe { mapping.activate() };
        let result = mapping.map_range(&range, PhysicalAddress(pa), flags, constraints);
        // SAFETY: As above.
        unsafe { mapping.deactivate(ttbr) };
        let mut levels = Vec::new();
        mapping
            .walk_range(&block, &mut |_, _, level| {
                levels.push(level);
                Ok(())
            })
            .unwrap();
        assert_eq!(levels, [2], "The live block mapping was split");
        result
    }

    /// Maps a block at `BLOCK_SIZE`, makes it live, and then calls `map_range` with the given
    /// arguments, which must fail rather than split the live block mapping.
    fn remap_live_block(
        range: MemoryRegion,
        pa: usize,
        flags: El1Attributes,
        constraints: Constraints,
    ) {
        let result = try_remap_live_block(range, pa, flags, constraints);
        assert!(
            matches!(result, Err(MapError::BreakBeforeMakeViolation(_))),
            "map_range returned {result:?}"
        );
    }

    #[test]
    fn split_live_block_without_block_mappings() {
        remap_live_block(
            MemoryRegion::new(BLOCK_SIZE, 2 * BLOCK_SIZE),
            BLOCK_SIZE,
            NORMAL | El1Attributes::READ_ONLY,
            Constraints::NO_BLOCK_MAPPINGS,
        );
    }

    #[test]
    fn split_live_block_for_unaligned_pa() {
        remap_live_block(
            MemoryRegion::new(BLOCK_SIZE, 2 * BLOCK_SIZE),
            BLOCK_SIZE + PAGE_SIZE,
            NORMAL,
            Constraints::empty(),
        );
    }

    /// A physical address that isn't page aligned is rounded down, so this leaves the live block
    /// mapping unchanged.
    #[test]
    fn remap_live_block_for_pa_with_offset() {
        let result = try_remap_live_block(
            MemoryRegion::new(BLOCK_SIZE, 2 * BLOCK_SIZE),
            BLOCK_SIZE + 0x123,
            NORMAL,
            Constraints::empty(),
        );
        assert_eq!(result, Ok(()));
    }

    /// A physical address that isn't page aligned is rounded down, so it doesn't prevent block
    /// mappings if the address it is rounded down to is suitably aligned, nor does it make
    /// `map_range` split a block mapping that already maps that address.
    #[test]
    fn map_block_for_pa_with_offset() {
        let mut mapping = Mapping::new(IdTranslation::new(), 1, El1And0::with_asid(1));
        let block = MemoryRegion::new(BLOCK_SIZE, 2 * BLOCK_SIZE);
        for pa in [BLOCK_SIZE + 0x123, BLOCK_SIZE + 0x456] {
            mapping
                .map_range(&block, PhysicalAddress(pa), NORMAL, Constraints::empty())
                .unwrap();
            let mut descriptors = Vec::new();
            mapping
                .walk_range(&block, &mut |_, d, level| {
                    descriptors.push((level, d.output_address()));
                    Ok(())
                })
                .unwrap();
            assert_eq!(descriptors, [(2, PhysicalAddress(BLOCK_SIZE))]);
        }
    }

    /// `UpdatableDescriptor::set` rounds down a physical address that isn't page aligned as well,
    /// so setting a live descriptor to such an address within the page it maps is permitted.
    #[test]
    fn set_live_descriptor_to_pa_with_offset() {
        let mut mapping = Mapping::new(IdTranslation::new(), 1, El1And0::with_asid(1));
        let block = MemoryRegion::new(BLOCK_SIZE, 2 * BLOCK_SIZE);
        mapping
            .map_range(
                &block,
                PhysicalAddress(BLOCK_SIZE),
                NORMAL,
                Constraints::empty(),
            )
            .unwrap();
        // SAFETY: This doesn't actually activate the page table in tests, it just treats it as
        // active for the sake of BBM rules.
        let ttbr = unsafe { mapping.activate() };
        let result = mapping.modify_range(&block, &|_, d| {
            let flags = d.flags();
            d.set(d.output_address() + 0x123, flags)
        });
        // SAFETY: As above.
        unsafe { mapping.deactivate(ttbr) };
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn split_live_block_for_different_pa() {
        remap_live_block(
            MemoryRegion::new(BLOCK_SIZE + PAGE_SIZE, BLOCK_SIZE + 2 * PAGE_SIZE),
            BLOCK_SIZE,
            NORMAL,
            Constraints::empty(),
        );
    }

    #[test]
    fn split_live_block_for_pa_below_offset() {
        remap_live_block(
            MemoryRegion::new(BLOCK_SIZE + PAGE_SIZE, BLOCK_SIZE + 2 * PAGE_SIZE),
            0,
            NORMAL,
            Constraints::empty(),
        );
    }

    /// The ASID is taken from the translation regime, for translation regimes that have one.
    #[test]
    fn asid_from_regime() {
        let mapping = Mapping::new(IdTranslation::new(), 1, El1And0::with_asid(42));
        assert_eq!(mapping.asid(), 42);
        let mapping = Mapping::new(IdTranslation::new(), 1, El2And0::with_asid(7));
        assert_eq!(mapping.asid(), 7);
        // EL2 has no ASID, so there is nothing to pass.
        let mapping = Mapping::new(IdTranslation::new(), 1, El2);
        let () = mapping.asid();
    }

    /// The VA range is taken from the translation, and an identity translation always covers the
    /// lower VA range.
    #[test]
    fn va_range_from_translation() {
        const UPPER_VA: usize = 0xffff_ffff_8000_0000;
        let region = MemoryRegion::new(UPPER_VA, UPPER_VA + PAGE_SIZE);

        let mut idmap = Mapping::new(IdTranslation::new(), 0, El1And0::with_asid(1));
        assert_eq!(idmap.root.va_range_or_unit(), VaRange::Lower);
        assert_eq!(
            idmap.map_fixed_range(&region, NORMAL, Constraints::empty()),
            Err(MapError::AddressRange(region.start()))
        );

        let mut upper = Mapping::new(
            LinearTranslation::new(1 << 39, VaRange::Upper),
            0,
            El1And0::with_asid(1),
        );
        assert_eq!(upper.root.va_range_or_unit(), VaRange::Upper);
        assert_eq!(
            upper.map_fixed_range(&region, NORMAL, Constraints::empty()),
            Ok(())
        );
    }

    /// A translation for the upper VA range can't be used with a translation regime which only
    /// has the lower VA range.
    #[test]
    #[should_panic(expected = "Translation regime El2 doesn't support the Upper VA range.")]
    fn upper_va_range_needs_two_va_ranges() {
        Mapping::new(
            LinearTranslation::<El23Attributes>::new(1 << 39, VaRange::Upper),
            1,
            El2,
        );
    }
}
