import React, { useEffect, useRef, useState } from "react";
import {
  Plus,
  Search,
  FolderKanban,
  FolderOpen,
  Code2,
  Trash2,
  X,
  ChevronDown,
  ChevronRight,
  PanelLeftClose,
  ListFilter,
  Sun,
  Moon,
  SlidersHorizontal,
} from "lucide-react";
import type {
  ChatSessionItem,
  SavedProject,
  SidebarSection,
  ThemeMode,
  UserProfile,
} from "../types/studio";
import { getProfileDisplayMeta } from "../utils/profileHelpers";
import { UI_LAYER_PRIORITY } from "../utils/uiLayerStack";
import { useEscapeLayer } from "../utils/useUiLayerHooks";
import { groupSessionsByDate } from "../utils/sessionGrouping";

interface SidebarProps {
  isMobile: boolean;
  isSidebarOpen: boolean;
  onCloseMobile: () => void;
  onToggleSidebar: () => void;
  activeSection: SidebarSection;
  onSelectCodeMode: () => void;
  onNewChat: () => void;
  projects: SavedProject[];
  currentProjectId: number | null;
  onOpenNewProjectModal: () => void;
  onOpenProject: (proj: SavedProject) => void;
  onDeleteProject: (id: number, e: React.MouseEvent) => void;
  sessionSearch: string;
  onSearchChange: (val: string) => void;
  sessions: ChatSessionItem[];
  currentSessionId: string;
  onSelectSession: (sessionId: string) => void;
  onDeleteSession: (sessionId: string, e: React.MouseEvent) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  onOpenSettings: () => void;
  userProfile?: UserProfile | null;
  searchFocusSignal?: number;
}

export function Sidebar({
  isMobile,
  isSidebarOpen,
  onCloseMobile,
  onToggleSidebar,
  activeSection,
  onSelectCodeMode,
  onNewChat,
  projects,
  currentProjectId,
  onOpenNewProjectModal,
  onOpenProject,
  onDeleteProject,
  sessionSearch,
  onSearchChange,
  sessions,
  currentSessionId,
  onSelectSession,
  onDeleteSession,
  theme,
  onToggleTheme,
  onOpenSettings,
  userProfile,
  searchFocusSignal = 0,
}: SidebarProps) {
  const [isProjectsOpen, setIsProjectsOpen] = useState(
    () => currentProjectId !== null || projects.length > 0,
  );
  const [isChatsOpen, setIsChatsOpen] = useState(true);
  const [isSearchOpen, setIsSearchOpen] = useState(false);
  const [showAllSessions, setShowAllSessions] = useState(false);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const profileMeta = getProfileDisplayMeta(userProfile);

  useEscapeLayer(
    "mobile-sidebar",
    isMobile && isSidebarOpen,
    UI_LAYER_PRIORITY.MOBILE_SIDEBAR,
    onCloseMobile,
  );

  useEffect(() => {
    if (currentProjectId !== null) {
      setIsProjectsOpen(true);
    }
  }, [currentProjectId]);

  useEffect(() => {
    if (isSearchOpen) {
      window.setTimeout(() => searchInputRef.current?.focus(), 40);
    }
  }, [isSearchOpen]);

  useEffect(() => {
    if (searchFocusSignal > 0) {
      setIsChatsOpen(true);
      setIsSearchOpen(true);
      window.setTimeout(() => searchInputRef.current?.focus(), 60);
    }
  }, [searchFocusSignal]);

  const showSearchField = isSearchOpen || sessionSearch.trim().length > 0;
  const visibleSessions =
    showAllSessions || sessionSearch.trim().length > 0
      ? sessions
      : sessions.slice(0, 8);
  const groupedVisibleSessions = groupSessionsByDate(visibleSessions);
  const hasMoreSessions =
    !showAllSessions &&
    sessionSearch.trim().length === 0 &&
    sessions.length > 8;

  const navItemClass = (isActive: boolean) =>
    `w-full min-h-[34px] flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border text-[13.5px] transition-colors cursor-pointer whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#18181B]/20 dark:focus-visible:ring-[#ECEEF0]/20 ${
      isActive
        ? "bg-[#E8EAEE] dark:bg-[#252930] border-[#D5D9E0] dark:border-[#32363E] text-[#18181B] dark:text-[#ECEEF0] font-medium"
        : "border-transparent text-[#3F3F46] dark:text-[#C4C9D2] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24]"
    }`;

  return (
    <>
      {isMobile && isSidebarOpen && (
        <div
          onClick={onCloseMobile}
          className="fixed inset-0 bg-black/45 backdrop-blur-xs z-40 transition-opacity"
        />
      )}

      <aside
        aria-hidden={!isSidebarOpen}
        className={`bg-[#F4F5F7] dark:bg-[#141619] text-[#18181B] dark:text-[#ECEEF0] flex flex-col min-h-0 select-none overflow-hidden ${
          isMobile
            ? `fixed inset-y-0 left-0 z-50 w-[260px] max-w-[85vw] border-r border-[#E4E6EA] dark:border-[#1F2228] shadow-xl transition-transform duration-200 ease-out ${
                isSidebarOpen
                  ? "translate-x-0"
                  : "-translate-x-full pointer-events-none"
              }`
            : `shrink-0 transition-[width,opacity] duration-200 ease-out ${
                isSidebarOpen
                  ? "w-[252px] opacity-100 border-r border-[#E4E6EA] dark:border-[#1F2228]"
                  : "w-0 opacity-0 border-r-0 pointer-events-none"
              }`
        }`}
      >
        <div
          className={
            isMobile
              ? "w-full min-w-0 flex-1 flex flex-col min-h-0"
              : "w-[252px] min-w-[252px] flex-1 flex flex-col min-h-0"
          }
        >
          {/* 1. YUQORI BREND VA YON PANEL TUGMASI (Claude uslubida) */}
          <div className="h-12 px-3 flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              <button
                id="sidebar-collapse-btn"
                type="button"
                tabIndex={isSidebarOpen ? 0 : -1}
                onClick={isMobile ? onCloseMobile : onToggleSidebar}
                className="w-9 h-9 min-w-[36px] min-h-[36px] flex items-center justify-center rounded-lg text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24] transition-colors cursor-pointer shrink-0"
                title="Yon panelni yopish"
                aria-label="Yon panelni yopish"
              >
                {isMobile ? (
                  <X className="w-4 h-4" />
                ) : (
                  <PanelLeftClose className="w-4 h-4" />
                )}
              </button>
              <span
                className="text-[17px] font-semibold tracking-tight text-[#18181B] dark:text-[#ECEEF0] truncate"
                style={{ fontFamily: "Georgia, 'Times New Roman', serif" }}
              >
                BehrubekAi
              </span>
            </div>
          </div>

          {/* 2. ASOSIY NAVIGATSIYA (+ Yangi, Qidirish, Loyihalar, Kod) */}
          <nav
            aria-label="Asosiy bo'limlar"
            className="px-2 pt-1 pb-2 space-y-1 shrink-0"
          >
            <button
              id="new-session-btn"
              type="button"
              tabIndex={isSidebarOpen ? 0 : -1}
              onClick={onNewChat}
              className={navItemClass(false)}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Plus className="w-4 h-4 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
                <span>Yangi suhbat</span>
              </span>
            </button>

            <button
              id="nav-search-btn"
              type="button"
              tabIndex={isSidebarOpen ? 0 : -1}
              onClick={() => {
                setIsChatsOpen(true);
                setIsSearchOpen((prev) => !prev);
              }}
              className={navItemClass(isSearchOpen)}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Search className="w-4 h-4 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
                <span>Qidirish</span>
              </span>
            </button>

            {/* Loyihalar (kengayadigan bo'lim) */}
            <div id="sidebar-projects-section">
              <div className="flex items-center gap-0.5">
                <button
                  id="nav-projects-btn"
                  type="button"
                  tabIndex={isSidebarOpen ? 0 : -1}
                  aria-expanded={isProjectsOpen}
                  aria-current={activeSection === "projects" ? "page" : undefined}
                  onClick={() => setIsProjectsOpen((prev) => !prev)}
                  className={navItemClass(activeSection === "projects")}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <FolderKanban className="w-4 h-4 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
                    <span>Loyihalar</span>
                  </span>
                  <span className="flex items-center gap-1 text-[11px] font-mono tabular-nums text-[#71717A] dark:text-[#7D7B73] shrink-0">
                    {projects.length > 0 && <span>{projects.length}</span>}
                    {isProjectsOpen ? (
                      <ChevronDown className="w-3 h-3" />
                    ) : (
                      <ChevronRight className="w-3 h-3" />
                    )}
                  </span>
                </button>
              </div>

              {isProjectsOpen && (
                <div className="mt-0.5 ml-3 pl-2.5 border-l border-[#DFE2E7] dark:border-[#252930] space-y-0.5 max-h-44 overflow-y-auto overflow-x-hidden pr-0.5">
                  {projects.map((proj) => {
                    const isAct = currentProjectId === proj.id;
                    const fileCount = proj.files
                      ? Object.keys(proj.files).length
                      : 0;
                    return (
                      <div
                        key={proj.id}
                        className={`group flex items-center justify-between gap-1 rounded-lg border text-[12.5px] transition-colors min-w-0 ${
                          isAct
                            ? "bg-[#E8EAEE] dark:bg-[#252930] border-[#D5D9E0] dark:border-[#32363E] text-[#18181B] dark:text-[#ECEEF0] font-medium"
                            : "border-transparent text-[#52525B] dark:text-[#A8A69E] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24]"
                        }`}
                      >
                        <button
                          type="button"
                          tabIndex={isSidebarOpen ? 0 : -1}
                          aria-current={isAct ? "page" : undefined}
                          onClick={() => onOpenProject(proj)}
                          className="flex items-center justify-between gap-1.5 flex-1 min-w-0 px-2 py-1.5 min-h-[34px] text-left cursor-pointer"
                        >
                          <span className="flex items-center gap-1.5 min-w-0 flex-1">
                            <FolderOpen
                              className={`w-3.5 h-3.5 shrink-0 ${
                                isAct
                                  ? "text-[#B86B43] dark:text-[#DC8E64]"
                                  : "opacity-75"
                              }`}
                            />
                            <span className="truncate">{proj.title}</span>
                          </span>
                          {fileCount > 0 && (
                            <span className="text-[10.5px] font-mono tabular-nums opacity-65 shrink-0">
                              {fileCount}
                            </span>
                          )}
                        </button>
                        <button
                          type="button"
                          tabIndex={isSidebarOpen ? 0 : -1}
                          onClick={(e) => onDeleteProject(proj.id, e)}
                          className={`${
                            isMobile
                              ? "w-9 h-9 min-w-[36px] min-h-[36px] opacity-100"
                              : "w-8 h-8 min-w-[32px] min-h-[32px] [@media(hover:none)]:opacity-100 [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100 focus-visible:opacity-100"
                          } mr-0.5 flex items-center justify-center text-[#71717A] hover:text-rose-500 hover:bg-[#DFDDD4]/70 dark:hover:bg-[#35342F] rounded-md transition-[opacity,color,background-color] cursor-pointer shrink-0`}
                          title="Loyihani o'chirish"
                          aria-label={`${proj.title} loyihasini o'chirish`}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    );
                  })}

                  <button
                    id="new-project-toggle-btn"
                    type="button"
                    tabIndex={isSidebarOpen ? 0 : -1}
                    onClick={onOpenNewProjectModal}
                    className="w-full flex items-center gap-1.5 px-2 py-1.5 min-h-[32px] rounded-lg text-[12px] text-[#7A776F] dark:text-[#8E8C84] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24] transition-colors cursor-pointer"
                  >
                    <Plus className="w-3.5 h-3.5 shrink-0" />
                    <span>Yangi loyiha</span>
                  </button>
                </div>
              )}
            </div>

            <button
              id="nav-code-btn"
              type="button"
              tabIndex={isSidebarOpen ? 0 : -1}
              aria-current={activeSection === "code" ? "page" : undefined}
              onClick={onSelectCodeMode}
              className={navItemClass(activeSection === "code")}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Code2 className="w-4 h-4 text-[#6B7280] dark:text-[#9CA3AF] shrink-0" />
                <span>Kod</span>
              </span>
            </button>
          </nav>

          {/* 3. PASTKI QISM: SUHBATLAR RO'YXATI (Claude 'Chats and tasks' uslubida) */}
          <div
            id="sidebar-recents-section"
            className="flex-1 flex flex-col min-h-0 px-2 pt-3 pb-2"
          >
            <div className="px-2 pb-1.5 flex items-center justify-between gap-1 shrink-0">
              <button
                type="button"
                tabIndex={isSidebarOpen ? 0 : -1}
                onClick={() => setIsChatsOpen((prev) => !prev)}
                className="inline-flex items-center gap-1 text-[12px] font-medium text-[#7A776F] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors cursor-pointer"
              >
                <span>Suhbatlar</span>
                {isChatsOpen ? (
                  <ChevronDown className="w-3 h-3" />
                ) : (
                  <ChevronRight className="w-3 h-3" />
                )}
              </button>

              <button
                type="button"
                tabIndex={isSidebarOpen ? 0 : -1}
                onClick={() => {
                  setIsChatsOpen(true);
                  setIsSearchOpen((prev) => !prev);
                }}
                className="w-8 h-8 min-w-[32px] min-h-[32px] flex items-center justify-center rounded-md text-[#7A776F] dark:text-[#8E8C84] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24] transition-colors cursor-pointer"
                title="Suhbatlarni filtrlash"
                aria-label="Suhbatlarni filtrlash"
                aria-expanded={showSearchField}
              >
                <ListFilter className="w-3.5 h-3.5" />
              </button>
            </div>

            {showSearchField && (
              <div className="px-1 pb-2 shrink-0">
                <div className="relative flex items-center">
                  <Search className="w-3.5 h-3.5 text-[#71717A] absolute left-2.5 pointer-events-none" />
                  <input
                    ref={searchInputRef}
                    id="session-search-input"
                    type="text"
                    tabIndex={isSidebarOpen ? 0 : -1}
                    value={sessionSearch}
                    onChange={(e) => onSearchChange(e.target.value)}
                    placeholder="Suhbat qidirish..."
                    className="w-full pl-8 pr-8 py-1.5 rounded-lg bg-white dark:bg-[#181A1F] border border-[#DFE2E7] dark:border-[#2B2F36] text-[12.5px] text-[#18181B] dark:text-[#ECEEF0] placeholder:text-[#71717A] dark:placeholder:text-[#7D7B73] focus:outline-none focus:border-[#C2C7D0] dark:focus:border-[#3F3F46] transition-colors"
                  />
                  <button
                    type="button"
                    tabIndex={isSidebarOpen ? 0 : -1}
                    onClick={() => {
                      onSearchChange("");
                      setIsSearchOpen(false);
                    }}
                    title="Qidiruvni yopish"
                    aria-label="Qidiruvni yopish"
                    className="w-7 h-7 flex items-center justify-center rounded-md absolute right-1 text-[#71717A] hover:text-[#18181B] dark:hover:text-[#ECEEF0] cursor-pointer"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            )}

            {isChatsOpen && (
              <div className="flex-1 overflow-y-auto overflow-x-hidden space-y-0.5 min-h-0 pr-0.5">
                {visibleSessions.length === 0 ? (
                  <div className="px-2.5 py-1.5 text-[12.5px] text-[#71717A] dark:text-[#7D7B73]">
                    {sessionSearch ? "Natija topilmadi" : "Suhbatlar yo'q"}
                  </div>
                ) : (
                  <>
                    {groupedVisibleSessions.map((group) => (
                      <div key={group.key} className="space-y-0.5 pt-2 first:pt-0">
                        <div className="px-2.5 pb-0.5 text-[10.5px] font-medium tracking-wide text-[#71717A] dark:text-[#7D7B73]">
                          {group.label}
                        </div>
                        {group.items.map((s) => {
                          const isAct =
                            currentSessionId === s.session_id &&
                            currentProjectId === null;
                          return (
                            <div
                              key={s.session_id}
                              className={`group flex items-center justify-between gap-1 rounded-lg text-[13px] transition-colors min-w-0 ${
                                isAct
                                  ? "bg-[#E8EAEE] dark:bg-[#252930] text-[#18181B] dark:text-[#ECEEF0] font-medium"
                                  : "text-[#3F3F46] dark:text-[#C4C9D2] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24]"
                              }`}
                            >
                              <button
                                type="button"
                                tabIndex={isSidebarOpen ? 0 : -1}
                                aria-current={isAct ? "page" : undefined}
                                title={s.title}
                                onClick={() => onSelectSession(s.session_id)}
                                className="flex items-center gap-2.5 flex-1 min-w-0 px-2.5 py-1.5 min-h-[36px] text-left cursor-pointer"
                              >
                                <span
                                  className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                                    isAct
                                      ? "bg-[#C87D55] dark:bg-[#DC8E64]"
                                      : "border border-[#9CA3AF]/70 dark:border-[#6B7280]"
                                  }`}
                                  aria-hidden="true"
                                />
                                <span className="truncate">{s.title}</span>
                              </button>
                              <button
                                type="button"
                                tabIndex={isSidebarOpen ? 0 : -1}
                                onClick={(e) => onDeleteSession(s.session_id, e)}
                                className={`${
                                  isMobile
                                    ? "w-9 h-9 min-w-[36px] min-h-[36px] opacity-100"
                                    : "w-8 h-8 min-w-[32px] min-h-[32px] [@media(hover:none)]:opacity-100 [@media(hover:hover)]:opacity-0 [@media(hover:hover)]:group-hover:opacity-100 [@media(hover:hover)]:group-focus-within:opacity-100 focus-visible:opacity-100"
                                } mr-0.5 flex items-center justify-center text-[#71717A] hover:text-rose-500 hover:bg-[#DFDDD4]/70 dark:hover:bg-[#35342F] rounded-md transition-[opacity,color,background-color] cursor-pointer shrink-0`}
                                title="Suhbatni o'chirish"
                                aria-label={`${s.title} suhbatini o'chirish`}
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </div>
                          );
                        })}
                      </div>
                    ))}

                    {hasMoreSessions && (
                      <button
                        type="button"
                        tabIndex={isSidebarOpen ? 0 : -1}
                        onClick={() => setShowAllSessions(true)}
                        className="w-full text-left px-2.5 py-1.5 min-h-[34px] text-[12.5px] text-[#7A776F] dark:text-[#8E8C84] hover:text-[#18181B] dark:hover:text-[#ECEEF0] transition-colors cursor-pointer"
                      >
                        Barchasini ko'rish
                      </button>
                    )}
                  </>
                )}
              </div>
            )}
          </div>

          {/* 4. PASTKI PROFIL VA SOZLAMALAR PANELI */}
          <div className="px-2.5 py-2 border-t border-[#E4E6EA] dark:border-[#1F2228] flex items-center justify-between gap-1.5 shrink-0">
            <div
              id="sidebar-profile-identity"
              className="flex items-center gap-2.5 px-1.5 py-1 rounded-lg min-w-0 flex-1 select-text"
              title={
                profileMeta.role
                  ? `${profileMeta.displayName} — ${profileMeta.role}`
                  : profileMeta.displayName
              }
            >
              <span
                aria-hidden="true"
                className="w-8 h-8 rounded-full bg-[#C87D55]/15 dark:bg-[#C87D55]/20 border border-[#C87D55]/30 dark:border-[#C87D55]/35 text-[#8F4826] dark:text-[#E7A683] text-[12.5px] font-semibold flex items-center justify-center shrink-0 select-none"
              >
                {profileMeta.initial}
              </span>
              <div className="min-w-0 flex-1 leading-tight">
                <span className="block text-[13px] font-medium text-[#18181B] dark:text-[#ECEEF0] truncate">
                  {profileMeta.displayName}
                </span>
                {profileMeta.role && (
                  <span className="block text-[11px] text-[#7A776F] dark:text-[#8E8C84] truncate">
                    {profileMeta.role}
                  </span>
                )}
              </div>
            </div>

            <div className="flex items-center gap-1 shrink-0">
              <button
                id="theme-toggle-btn"
                type="button"
                tabIndex={isSidebarOpen ? 0 : -1}
                onClick={onToggleTheme}
                className="w-10 h-10 md:w-9 md:h-9 min-w-[36px] min-h-[36px] flex items-center justify-center rounded-lg text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24] active:scale-[0.97] transition-colors cursor-pointer"
                title={theme === "dark" ? "Yorug' rejimga o'tish" : "To'q rejimga o'tish"}
                aria-label={
                  theme === "dark"
                    ? "Yorug' rejimga o'tish"
                    : "To'q rejimga o'tish"
                }
              >
                {theme === "dark" ? (
                  <Sun className="w-4 h-4" />
                ) : (
                  <Moon className="w-4 h-4" />
                )}
              </button>

              <button
                id="open-settings-btn"
                type="button"
                tabIndex={isSidebarOpen ? 0 : -1}
                onClick={onOpenSettings}
                className="w-10 h-10 md:w-9 md:h-9 min-w-[36px] min-h-[36px] flex items-center justify-center rounded-lg text-[#6B7280] dark:text-[#9CA3AF] hover:text-[#18181B] dark:hover:text-[#ECEEF0] hover:bg-[#ECEEF1] dark:hover:bg-[#1C1F24] active:scale-[0.97] transition-colors cursor-pointer"
                title="Sozlamalar"
                aria-label="Sozlamalar"
              >
                <SlidersHorizontal className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      </aside>
    </>
  );
}
