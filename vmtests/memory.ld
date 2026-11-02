/*
 * Copyright 2026 The aarch64-paging Authors.
 * This project is dual-licensed under Apache 2.0 and MIT terms.
 * See LICENSE-APACHE and LICENSE-MIT for details.
 */

/*
 * QEMU loads the image at its link address, and puts the device tree at the start of RAM at
 * 0x4000_0000 if it fits below the image.
 */
MEMORY
{
	image : ORIGIN = 0x40200000, LENGTH = 16M
}
