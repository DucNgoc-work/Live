from server.rtc_manager import rtc_manager

async def handle_offer(sdp: str, sdp_type: str, avatar_id: str | None = None) -> dict:
    return await rtc_manager.create_session(sdp, sdp_type, avatar_id=avatar_id)

async def cleanup_pcs():
    await rtc_manager.close_all()
